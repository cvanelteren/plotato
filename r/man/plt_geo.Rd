\name{plt_geo_axes}
\alias{plt_geo_axes}
\alias{plt_basemap}
\alias{plt_choropleth}
\alias{plt_geojson}
\alias{plt_geo_raster}
\alias{plt_great_circle}
\alias{plt_tissot}
\alias{plt_north_arrow}
\alias{plt_geo_scalebar}
\alias{plt_geo_scatter}
\alias{plt_geo_line}
\alias{plt_geo_contourf}
\alias{plt_geo_barbs}
\alias{plt_hillshade}
\title{Geographic Projections, Cartography, Choropleths, and Rasters}
\description{
Configure any of Plotato's 51 built-in map projections, apply basemap presets,
plot Natural Earth or GeoJSON choropleths, reproject geographic scalar rasters
and hillshade relief, and overlay great circles, Tissot indicatrices, wind
barbs, North arrows, and geodesic scalebars.
}
\usage{
plt_geo_axes(
  fig,
  projection = "robinson",
  ax = 1L,
  center_lon = NaN,
  center_lat = NaN
)

plt_basemap(fig, preset = "physical", ax = 1L)

plt_choropleth(
  fig,
  codes,
  values,
  ax = 1L,
  cmap = "Viridis",
  vmin = NaN,
  vmax = NaN,
  missing_color = NULL
)

plt_geojson(
  fig,
  geojson,
  value_property,
  ax = 1L,
  cmap = "Viridis",
  vmin = NaN,
  vmax = NaN,
  missing_color = NULL
)

plt_geo_raster(
  fig,
  data,
  ax = 1L,
  extent = c(-180.0, 180.0, -90.0, 90.0),
  cmap = "Viridis",
  vmin = NaN,
  vmax = NaN,
  interp = "bilinear",
  nodata = NaN,
  out_rows = 256L,
  out_cols = 512L,
  alpha = 1.0
)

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

plt_tissot(
  fig,
  lons,
  lats,
  ax = 1L,
  radius_km = 500.0,
  color = NULL,
  alpha = 0.35
)

plt_north_arrow(
  fig,
  ax = 1L,
  x = 0.92,
  y = 0.86,
  size = 0.10,
  label = "N"
)

plt_geo_scalebar(
  fig,
  ax = 1L,
  x = 0.08,
  y = 0.08,
  length_km = 0.0,
  units = "km"
)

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
\item{projection}{Canonical map projection name (see \code{plt_geo_projections()}).}
\item{ax}{1-based integer subplot index (default \code{1L}).}
\item{center_lon, center_lat}{Optional projection center longitude and latitude in degrees.}
\item{preset}{Basemap preset name (\code{"physical"}, \code{"dark"}, \code{"minimal"}, \code{"voyager"}, \code{"ocean"}, \code{"blueprint"}).}
\item{codes}{Character vector of ISO-A3, ISO-A2, or country names.}
\item{values}{Numeric vector of country values.}
\item{cmap}{Colormap name (default \code{"Viridis"}).}
\item{vmin, vmax}{Optional color scale bounds (\code{NaN} for auto).}
\item{missing_color}{Optional fill color for missing features.}
\item{geojson}{GeoJSON document string.}
\item{value_property}{Feature property name holding numeric values.}
\item{data}{Numeric 2D matrix (\code{nrows x ncols}, row 1 = \code{lat_max}).}
\item{extent}{Numeric length-4 vector \code{c(lon_min, lon_max, lat_min, lat_max)}.}
\item{interp}{Raster resampling interpolation (\code{"bilinear"} or \code{"nearest"}).}
\item{nodata}{Optional sentinel nodata value (\code{NaN} disables).}
\item{out_rows, out_cols}{Output projected raster grid dimensions.}
\item{alpha}{Layer opacity in \code{(0, 1]}.}
\item{lon0, lat0, lon1, lat1}{Great-circle start and end longitude/latitude in degrees.}
\item{color}{Optional color string.}
\item{linewidth}{Line width in points.}
\item{n_arrows}{Number of directional arrowheads.}
\item{label}{Optional legend or North arrow label.}
\item{lons, lats}{Numeric vectors of Tissot circle center longitudes and latitudes.}
\item{radius_km}{Tissot circle radius in kilometers.}
\item{x, y}{Axes-fraction anchor coordinates in \code{[0, 1]}.}
\item{size}{North arrow size fraction or scatter marker area.}
\item{length_km}{Scalebar distance in km (\code{0} for auto).}
\item{units}{Scalebar units (\code{"km"} or \code{"mi"}).}
\item{lon, lat}{Longitude and latitude coordinate vectors.}
\item{marker}{Optional marker symbol.}
\item{c}{Optional scalar values mapped through \code{cmap}.}
\item{linestyle}{Optional line style.}
\item{z}{Numeric 2D field matrix (\code{length(lat) x length(lon)}).}
\item{levels}{Optional explicit contour levels.}
\item{n_levels}{Number of automatic contour levels.}
\item{extend}{Contour extension mode.}
\item{u, v}{Wind vector components.}
\item{length_pt}{Wind barb shaft length in points.}
\item{elevation}{Numeric 2D elevation matrix.}
\item{azimuth_deg, altitude_deg}{Light source azimuth and altitude in degrees.}
\item{vert_exag}{Vertical exaggeration multiplier.}
\item{geo}{Logical; reproject hillshade via \code{plt_geo_raster()} when \code{TRUE}.}
}
\value{
The modified \code{plotato_figure} object, invisibly.
}
\examples{
\dontrun{
fig <- plotato_figure(width = 7, height = 4) |>
  plt_geo_axes("robinson") |>
  plt_basemap("physical") |>
  plt_choropleth(c("USA", "FRA", "JPN"), c(10, 20, 30)) |>
  plt_north_arrow() |>
  plt_geo_scalebar()
}
}
