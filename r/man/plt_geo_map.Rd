\name{plt_geo_map}
\alias{plt_geo_axes}
\alias{plt_basemap}
\alias{plt_choropleth}
\alias{plt_geojson}
\alias{plt_geo_raster}
\title{Geographic Map Projections, Basemaps, Choropleths, and Projected Rasters}
\description{
Configure any of Plotato's 51 built-in cartographic projections, apply curated basemap presets, shade Natural Earth 110m country or GeoJSON choropleths, and inverse-project 2D geophysical scalar rasters.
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
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{projection}{Canonical projection name (see \code{plt_geo_projections()}).}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{center_lon}{Optional central longitude in degrees (\code{NaN} for projection default).}
\item{center_lat}{Optional central latitude in degrees (\code{NaN} for projection default).}
\item{preset}{Basemap preset name (\code{"physical"}, \code{"dark"}, \code{"minimal"}, \code{"voyager"}, \code{"ocean"}, \code{"blueprint"}).}
\item{codes}{Character vector of ISO-A3, ISO-A2, or country names.}
\item{values}{Numeric vector of country values (same length as \code{codes}).}
\item{cmap}{Colormap name (default \code{"Viridis"}).}
\item{vmin}{Optional lower color scale limit (\code{NaN} for auto).}
\item{vmax}{Optional upper color scale limit (\code{NaN} for auto).}
\item{missing_color}{Optional fill color for countries absent from \code{codes}.}
\item{geojson}{Character scalar containing a GeoJSON document.}
\item{value_property}{Feature property name containing numeric values.}
\item{data}{Numeric 2D matrix (\code{nrows x ncols}, row 1 = \code{lat_max} north-up).}
\item{extent}{Length-4 numeric vector \code{c(lon_min, lon_max, lat_min, lat_max)}.}
\item{interp}{Resampling interpolation (\code{"bilinear"} or \code{"nearest"}).}
\item{nodata}{Optional sentinel nodata value (\code{NaN} disables sentinel masking).}
\item{out_rows}{Output projected raster row count (\code{0L} for default \code{256L}).}
\item{out_cols}{Output projected raster column count (\code{0L} for default \code{512L}).}
\item{alpha}{Layer opacity in \code{(0, 1]}.}
}
\value{
Each geographic map builder returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
codes <- c("USA", "DEU", "JPN", "BRA", "IND", "AUS", "NOR", "CAN")
renew_pct <- c(22.4, 46.8, 25.1, 84.2, 31.5, 35.9, 98.4, 67.2)
lats <- seq(88, -88, length.out = 36)
lons <- seq(-180, 180, length.out = 72)
sst <- outer(lats, lons,
  function(lat, lon) 28 * cos(lat * pi / 180)^2 + 2 * sin(lon * pi / 180))
fig <- plotato_figure(1L, 2L, width = 9.6, height = 3.8) |>
  plt_geo_axes("robinson", ax = 1L) |>
  plt_choropleth(codes, renew_pct, ax = 1L, cmap = "Viridis", vmin = 0,
    vmax = 100, missing_color = "#e5e7eb") |>
  plt_colorbar(ax = 1L, cmap = "Viridis", vmin = 0, vmax = 100,
    label = "Renewables (\%)") |>
  plt_format(ax = 1L, title = "Renewable Electricity Share") |>
  plt_geo_axes("mollweide", ax = 2L) |>
  plt_geo_raster(sst, ax = 2L, cmap = "Inferno", out_rows = 160L,
    out_cols = 320L) |>
  plt_format(ax = 2L, title = "Synthetic Sea Surface Temp (deg C)")
}
}
