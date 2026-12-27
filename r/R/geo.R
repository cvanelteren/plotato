#' Configure Geographic Map Projection on a Subplot
#'
#' Switches subplot `ax` into one of Plotato's 51 built-in cartographic
#' projections (such as `"robinson"`, `"mollweide"`, `"orthographic"`,
#' `"natural_earth"`, `"spilhaus"`, or `"healpix"`).
#'
#' @param fig A `plotato_figure` object.
#' @param projection Canonical projection name (see `plt_geo_projections()`).
#' @param ax 1-based subplot index (default `1L`).
#' @param center_lon Optional central longitude in degrees (`NaN` for projection default).
#' @param center_lat Optional central latitude in degrees (`NaN` for projection default).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' fig <- plotato_figure(width = 6.6, height = 3.8) |>
#'   plt_geo_axes(projection = "robinson", center_lon = 10) |>
#'   plt_basemap("minimal") |>
#'   plt_great_circle(-74.0, 40.7, 139.7, 35.7, color = "#c0392b", label = "NYC-Tokyo") |>
#'   plt_format(title = "Trans-Pacific Geodesic Corridor")
plt_geo_axes <- function(fig, projection = "robinson", ax = 1L, center_lon = NaN, center_lat = NaN) {
  .Call(
    C_plotato_set_axes_geo,
    assert_figure(fig),
    resolve_ax(ax),
    as.character(projection),
    as.numeric(center_lon),
    as.numeric(center_lat)
  )
  invisible(fig)
}

#' Apply a Curated Cartographic Basemap Preset
#'
#' Styles coastlines, land/ocean fills, borders, and graticules on a geographic
#' axes panel using a built-in basemap preset.
#'
#' @param fig A `plotato_figure` object.
#' @param preset Basemap preset name (`"physical"`, `"dark"`, `"minimal"`,
#'   `"voyager"`, `"ocean"`, `"blueprint"`).
#' @param ax 1-based subplot index (default `1L`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' fig <- plotato_figure(width = 6.6, height = 3.8) |>
#'   plt_geo_axes("natural_earth") |>
#'   plt_basemap("ocean") |>
#'   plt_north_arrow(x = 0.92, y = 0.85) |>
#'   plt_format(title = "Global Ocean Basemap")
plt_basemap <- function(fig, preset = "physical", ax = 1L) {
  .Call(C_plotato_set_basemap, assert_figure(fig), resolve_ax(ax), as.character(preset))
  invisible(fig)
}

#' Add a Global Country-Level Choropleth Layer
#'
#' Shades bundled Natural Earth 110m country polygons according to numeric
#' `values` keyed by ISO-A3, ISO-A2, or canonical country names.
#'
#' @param fig A `plotato_figure` object.
#' @param codes Character vector of ISO-A3, ISO-A2, or country names.
#' @param values Numeric vector of country values (same length as `codes`).
#' @param ax 1-based subplot index (default `1L`).
#' @param cmap Colormap name (default `"Viridis"`).
#' @param vmin Optional lower color scale limit (`NaN` for auto).
#' @param vmax Optional upper color scale limit (`NaN` for auto).
#' @param missing_color Optional fill color for countries absent from `codes`.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' codes <- c("USA", "DEU", "JPN", "BRA", "IND", "AUS", "NOR", "CAN")
#' renew_pct <- c(22.4, 46.8, 25.1, 84.2, 31.5, 35.9, 98.4, 67.2)
#' fig <- plotato_figure(width = 6.8, height = 3.8) |>
#'   plt_geo_axes("robinson") |>
#'   plt_choropleth(codes, renew_pct, cmap = "Viridis", vmin = 0, vmax = 100, missing_color = "#e5e7eb") |>
#'   plt_colorbar(cmap = "Viridis", vmin = 0, vmax = 100, label = "Renewable share (%)") |>
#'   plt_format(title = "Renewable Electricity Generation")
plt_choropleth <- function(
  fig,
  codes,
  values,
  ax = 1L,
  cmap = "Viridis",
  vmin = NaN,
  vmax = NaN,
  missing_color = NULL
) {
  .Call(
    C_plotato_add_country_choropleth,
    assert_figure(fig),
    resolve_ax(ax),
    as.character(codes),
    as.numeric(values),
    cmap,
    as.numeric(vmin),
    as.numeric(vmax),
    missing_color
  )
  invisible(fig)
}

#' Add a GeoJSON Feature Choropleth Layer
#'
#' Parses an inline GeoJSON polygon or feature collection and shades each
#' feature by the numeric property named `value_property`.
#'
#' @param fig A `plotato_figure` object.
#' @param geojson Character scalar containing a GeoJSON document.
#' @param value_property Feature property name containing numeric values.
#' @param ax 1-based subplot index (default `1L`).
#' @param cmap Colormap name (default `"Viridis"`).
#' @param vmin Optional lower color scale limit (`NaN` for auto).
#' @param vmax Optional upper color scale limit (`NaN` for auto).
#' @param missing_color Optional fill color for features missing `value_property`.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' gj <- paste0(
#'   '{"type":"FeatureCollection","features":[{"type":"Feature","properties":{"aqi":42.0},',
#'   '"geometry":{"type":"Polygon","coordinates":[[[-10,40],[10,40],[10,55],[-10,55],[-10,40]]]}}]}'
#' )
#' fig <- plotato_figure(width = 6.0, height = 3.8) |>
#'   plt_geo_axes("equirectangular") |>
#'   plt_geojson(gj, value_property = "aqi", cmap = "Plasma", vmin = 0, vmax = 100) |>
#'   plt_format(title = "Regional Air Quality Index")
plt_geojson <- function(
  fig,
  geojson,
  value_property,
  ax = 1L,
  cmap = "Viridis",
  vmin = NaN,
  vmax = NaN,
  missing_color = NULL
) {
  .Call(
    C_plotato_add_geojson_choropleth,
    assert_figure(fig),
    resolve_ax(ax),
    as.character(geojson),
    as.character(value_property),
    cmap,
    as.numeric(vmin),
    as.numeric(vmax),
    missing_color
  )
  invisible(fig)
}

#' Reproject a 2D Geographic Scalar Raster onto Map Axes
#'
#' Inverse-projects a north-up scalar raster matrix (`nrow` latitudes by `ncol`
#' longitudes) onto any of Plotato's 51 geographic projections with transparent
#' outside-limb and nodata masking.
#'
#' @param fig A `plotato_figure` object.
#' @param data Numeric 2D matrix (`nrows x ncols`, row 1 = `lat_max` north-up).
#' @param ax 1-based subplot index (default `1L`).
#' @param extent Length-4 numeric vector `c(lon_min, lon_max, lat_min, lat_max)`.
#' @param cmap Colormap name (default `"Viridis"`).
#' @param vmin Optional lower color scale limit (`NaN` for auto).
#' @param vmax Optional upper color scale limit (`NaN` for auto).
#' @param interp Resampling interpolation (`"bilinear"` or `"nearest"`).
#' @param nodata Optional sentinel nodata value (`NaN` disables sentinel masking).
#' @param out_rows Output projected raster row count (`0L` for default `256L`).
#' @param out_cols Output projected raster column count (`0L` for default `512L`).
#' @param alpha Layer opacity in `(0, 1]`.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' lats <- seq(88, -88, length.out = 40)
#' lons <- seq(-180, 180, length.out = 80)
#' sst <- outer(lats, lons, function(lat, lon) 28 * cos(lat * pi / 180)^2 + 2 * sin(lon * pi / 180))
#' fig <- plotato_figure(width = 6.8, height = 3.8) |>
#'   plt_geo_axes("mollweide") |>
#'   plt_geo_raster(sst, cmap = "Inferno", out_rows = 180L, out_cols = 360L) |>
#'   plt_format(title = "Synthetic Sea Surface Temperature (deg C)")
plt_geo_raster <- function(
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
) {
  if (!is.matrix(data)) data <- as.matrix(data)
  if (length(extent) != 4L) {
    stop("`extent` must be a numeric vector of length 4: c(lon_min, lon_max, lat_min, lat_max).", call. = FALSE)
  }
  .Call(
    C_plotato_add_geo_raster,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(t(data)),
    as.integer(nrow(data)),
    as.integer(ncol(data)),
    as.numeric(extent[[1L]]),
    as.numeric(extent[[2L]]),
    as.numeric(extent[[3L]]),
    as.numeric(extent[[4L]]),
    cmap,
    as.numeric(vmin),
    as.numeric(vmax),
    interp,
    as.numeric(nodata),
    as.integer(out_rows),
    as.integer(out_cols),
    as.numeric(alpha)
  )
  invisible(fig)
}

#' Add an Antimeridian-Safe Spherical Great-Circle Geodesic
#'
#' Draws a geodesic arc between `(lon0, lat0)` and `(lon1, lat1)` with optional
#' directional arrowheads along the route.
#'
#' @param fig A `plotato_figure` object.
#' @param lon0 Origin longitude in degrees.
#' @param lat0 Origin latitude in degrees.
#' @param lon1 Destination longitude in degrees.
#' @param lat1 Destination latitude in degrees.
#' @param ax 1-based subplot index (default `1L`).
#' @param color Optional line color string.
#' @param linewidth Line width in points (`0` for default).
#' @param n_arrows Number of directional arrowheads along the great circle.
#' @param label Optional legend label.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' fig <- plotato_figure(width = 6.6, height = 3.8) |>
#'   plt_geo_axes("robinson") |>
#'   plt_basemap("minimal") |>
#'   plt_great_circle(-0.1, 51.5, 151.2, -33.9, color = "#1b6ca8", n_arrows = 2L, label = "London-Sydney") |>
#'   plt_format(title = "Intercontinental Geodesic Path") |>
#'   plt_legend(loc = "lower left")
plt_great_circle <- function(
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
) {
  .Call(
    C_plotato_add_great_circle,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(lon0),
    as.numeric(lat0),
    as.numeric(lon1),
    as.numeric(lat1),
    color,
    as.numeric(linewidth),
    as.integer(n_arrows),
    label
  )
  invisible(fig)
}

#' Overlay Tissot Indicatrix Distortion Circles on a Map
#'
#' Draws equal-radius spherical ground circles centered at `(lons, lats)` to
#' visualize local area and angular projection distortion.
#'
#' @param fig A `plotato_figure` object.
#' @param lons Numeric vector of center longitudes in degrees.
#' @param lats Numeric vector of center latitudes in degrees.
#' @param ax 1-based subplot index (default `1L`).
#' @param radius_km Spherical circle ground radius in kilometers.
#' @param color Optional fill/stroke color string.
#' @param alpha Fill opacity in `(0, 1]`.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' lons <- rep(c(-120, -60, 0, 60, 120), 2L)
#' lats <- c(rep(0, 5L), rep(60, 5L))
#' fig <- plotato_figure(width = 6.6, height = 3.8) |>
#'   plt_geo_axes("mercator") |>
#'   plt_basemap("minimal") |>
#'   plt_tissot(lons, lats, radius_km = 550, color = "#c0392b", alpha = 0.32) |>
#'   plt_format(title = "Mercator Projection Distortion")
plt_tissot <- function(fig, lons, lats, ax = 1L, radius_km = 500.0, color = NULL, alpha = 0.35) {
  .Call(
    C_plotato_add_tissot,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(lons),
    as.numeric(lats),
    as.numeric(radius_km),
    color,
    as.numeric(alpha)
  )
  invisible(fig)
}

#' Add a Cartographic North Arrow Overlay
#'
#' Places a crisp two-tone compass North arrow anchored at axes-fraction
#' coordinates `(x, y)`.
#'
#' @param fig A `plotato_figure` object.
#' @param ax 1-based subplot index (default `1L`).
#' @param x Horizontal axes-fraction anchor in `[0, 1]`.
#' @param y Vertical axes-fraction anchor in `[0, 1]`.
#' @param size Arrow height fraction (`0` for default `0.11`).
#' @param label Cardinal label text (default `"N"`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' fig <- plotato_figure(width = 6.4, height = 3.8) |>
#'   plt_geo_axes("natural_earth") |>
#'   plt_basemap("physical") |>
#'   plt_north_arrow(x = 0.93, y = 0.84, size = 0.11, label = "N") |>
#'   plt_format(title = "Global Relief with North Arrow")
plt_north_arrow <- function(fig, ax = 1L, x = 0.92, y = 0.86, size = 0.10, label = "N") {
  .Call(
    C_plotato_add_north_arrow,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(x),
    as.numeric(y),
    as.numeric(size),
    label
  )
  invisible(fig)
}

#' Add a Geodesic Cartographic Scalebar Overlay
#'
#' Draws a latitude-aware alternating geodesic distance bar anchored at
#' axes-fraction coordinates `(x, y)`.
#'
#' @param fig A `plotato_figure` object.
#' @param ax 1-based subplot index (default `1L`).
#' @param x Horizontal axes-fraction anchor in `[0, 1]`.
#' @param y Vertical axes-fraction anchor in `[0, 1]`.
#' @param length_km Explicit scalebar distance in km (`0` for auto-selection).
#' @param units Distance units (`"km"` or `"mi"`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' fig <- plotato_figure(width = 6.4, height = 3.8) |>
#'   plt_geo_axes("robinson") |>
#'   plt_basemap("voyager") |>
#'   plt_geo_scalebar(x = 0.08, y = 0.09, length_km = 2000, units = "km") |>
#'   plt_format(title = "Global Map with Geodesic Scalebar")
plt_geo_scalebar <- function(fig, ax = 1L, x = 0.08, y = 0.08, length_km = 0.0, units = "km") {
  .Call(
    C_plotato_add_geo_scalebar,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(x),
    as.numeric(y),
    as.numeric(length_km),
    as.character(units)
  )
  invisible(fig)
}

#' Plot Projected Geographic Scatter Points
#'
#' Projects `(lon, lat)` station or event markers onto active geographic axes,
#' with optional scalar colormapping via `c` and `cmap`.
#'
#' @param fig A `plotato_figure` object.
#' @param lon Numeric vector of longitudes in degrees.
#' @param lat Numeric vector of latitudes in degrees.
#' @param ax 1-based subplot index (default `1L`).
#' @param size Marker area in `pt^2` (default `24.0`).
#' @param label Optional legend label.
#' @param color Optional uniform marker color string.
#' @param marker Optional marker symbol.
#' @param alpha Optional opacity in `(0, 1]`.
#' @param c Optional scalar values mapped through `cmap`.
#' @param cmap Optional colormap name when `c` is provided.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' lon <- c(-122.4, -74.0, -0.1, 13.4, 139.7, 151.2)
#' lat <- c(37.8, 40.7, 51.5, 52.5, 35.7, -33.9)
#' mag <- c(5.2, 4.1, 3.8, 4.5, 6.4, 4.9)
#' fig <- plotato_figure(width = 6.6, height = 3.8) |>
#'   plt_geo_axes("robinson") |>
#'   plt_basemap("minimal") |>
#'   plt_geo_scatter(lon, lat, size = 48, c = mag, cmap = "Inferno", label = "Stations") |>
#'   plt_series_colorbar(label = "Magnitude (Mw)") |>
#'   plt_format(title = "Seismic Monitoring Network")
plt_geo_scatter <- function(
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
) {
  plt_scatter(
    fig,
    x = lon,
    y = lat,
    ax = ax,
    size = size,
    label = label,
    color = color,
    marker = marker,
    alpha = alpha,
    c = c,
    cmap = cmap
  )
}

#' Plot a Projected Geographic Polyline Track
#'
#' Projects an ordered `(lon, lat)` trajectory (such as a storm track, drift
#' buoy, or vessel transect) onto active geographic axes.
#'
#' @param fig A `plotato_figure` object.
#' @param lon Numeric vector of longitudes in degrees.
#' @param lat Numeric vector of latitudes in degrees.
#' @param ax 1-based subplot index (default `1L`).
#' @param label Optional legend label.
#' @param color Optional line color string.
#' @param linewidth Line width in points (default `1.5`).
#' @param linestyle Optional line style (`"-"`, `"--"`, `"-."`, `":"`).
#' @param marker Optional vertex marker symbol.
#' @param alpha Optional opacity in `(0, 1]`.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' lon <- c(-42, -49, -56, -63, -70, -75, -72)
#' lat <- c(14, 17, 21, 25, 30, 36, 43)
#' fig <- plotato_figure(width = 6.4, height = 3.8) |>
#'   plt_geo_axes("robinson", center_lon = -45) |>
#'   plt_basemap("ocean") |>
#'   plt_geo_line(lon, lat, color = "#c0392b", linewidth = 2.0, marker = "o", label = "Storm track") |>
#'   plt_format(title = "North Atlantic Cyclone Track") |>
#'   plt_legend(loc = "lower left")
plt_geo_line <- function(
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
) {
  plt_plot(
    fig,
    x = lon,
    y = lat,
    ax = ax,
    label = label,
    color = color,
    linewidth = linewidth,
    linestyle = linestyle,
    marker = marker,
    alpha = alpha
  )
}

#' Plot Projected Filled Contours on Geographic Axes
#'
#' Draws filled contour bands for a 2D geophysical scalar field `z` defined on
#' longitude-latitude grids `(lon, lat)`.
#'
#' @param fig A `plotato_figure` object.
#' @param lon Numeric vector of longitudes in degrees (length `ncol(z)`).
#' @param lat Numeric vector of latitudes in degrees (length `nrow(z)`).
#' @param z Numeric 2D matrix (`length(lat) x length(lon)`).
#' @param ax 1-based subplot index (default `1L`).
#' @param levels Optional explicit contour levels.
#' @param n_levels Number of automatic contour levels.
#' @param extend Contour extension mode (`"neither"`, `"min"`, `"max"`, `"both"`).
#' @param cmap Colormap name (default `"Viridis"`).
#' @param alpha Band opacity in `(0, 1]` (default `0.85`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' lon <- seq(-180, 180, length.out = 60)
#' lat <- seq(-80, 80, length.out = 40)
#' slp <- outer(lat, lon, function(y, x) 1013 + 12 * cos(y * pi / 90) * sin(x * pi / 180))
#' fig <- plotato_figure(width = 6.8, height = 3.8) |>
#'   plt_geo_axes("robinson") |>
#'   plt_geo_contourf(lon, lat, slp, n_levels = 10L, cmap = "RdBu_r", alpha = 0.85) |>
#'   plt_series_colorbar(label = "SLP (hPa)") |>
#'   plt_format(title = "Mean Sea-Level Pressure")
plt_geo_contourf <- function(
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
) {
  plt_contourf(
    fig,
    x = lon,
    y = lat,
    z = z,
    ax = ax,
    levels = levels,
    n_levels = n_levels,
    extend = extend,
    cmap = cmap,
    alpha = alpha
  )
}

#' Plot Meteorological Wind Barbs on Geographic Axes
#'
#' Renders standard WMO meteorological wind barbs at `(lon, lat)` stations from
#' zonal (`u`) and meridional (`v`) wind vector components.
#'
#' @param fig A `plotato_figure` object.
#' @param lon Numeric vector of station longitudes in degrees.
#' @param lat Numeric vector of station latitudes in degrees.
#' @param u Zonal (eastward) wind component matching `length(lon)`.
#' @param v Meridional (northward) wind component matching `length(lon)`.
#' @param ax 1-based subplot index (default `1L`).
#' @param color Barb stroke color string (default `"#1f2937"`).
#' @param length_pt Wind barb shaft length in points (default `7.0`).
#' @param linewidth Barb stroke width in points (default `0.9`).
#' @param alpha Opacity in `(0, 1]` (default `1.0`).
#' @param label Optional legend label.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' grid <- expand.grid(lon = seq(-60, 20, by = 20), lat = seq(25, 65, by = 10))
#' u_kt <- 20 + 15 * sin(grid$lat * pi / 90)
#' v_kt <- 8 * cos(grid$lon * pi / 90)
#' fig <- plotato_figure(width = 6.6, height = 3.8) |>
#'   plt_geo_axes("robinson", center_lon = -20) |>
#'   plt_basemap("minimal") |>
#'   plt_geo_barbs(grid$lon, grid$lat, u_kt, v_kt, color = "#1b6ca8", length_pt = 8.0) |>
#'   plt_format(title = "500 hPa Jet Stream Wind Barbs")
plt_geo_barbs <- function(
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
) {
  xv <- as.numeric(lon)
  yv <- as.numeric(lat)
  uv <- as.numeric(u)
  vv <- as.numeric(v)
  if (length(xv) != length(yv) || length(xv) != length(uv) || length(xv) != length(vv)) {
    stop("`lon`, `lat`, `u`, and `v` must have the same length.", call. = FALSE)
  }
  ax0 <- resolve_ax(ax)
  patch_obj <- list(
    list(
      op = "add",
      path = sprintf("/axes/%d/series/-", ax0),
      value = list(
        Barbs = list(
          x = I(xv),
          y = I(yv),
          u = I(uv),
          v = I(vv),
          color = plotato_parse_color_rgba(color, 1.0),
          length_pt = as.numeric(length_pt),
          linewidth = as.numeric(linewidth),
          alpha = as.numeric(alpha),
          label = if (is.null(label)) NULL else as.character(label),
          zorder = 2L
        )
      )
    )
  )
  plt_apply_patch(fig, plotato_to_json(patch_obj, auto_unbox = TRUE))
}

#' Compute and Render Shaded Terrain Relief (Hillshade)
#'
#' Computes directional Lambertian illumination from a 2D digital elevation
#' matrix `elevation` and renders it as a shaded Cartesian heatmap or
#' inverse-projected geographic raster.
#'
#' @param fig A `plotato_figure` object.
#' @param elevation Numeric 2D elevation matrix (`nrows x ncols`).
#' @param ax 1-based subplot index (default `1L`).
#' @param azimuth_deg Light source azimuth in degrees clockwise from north (default `315`).
#' @param altitude_deg Light source altitude angle in degrees above horizon (default `45`).
#' @param vert_exag Vertical exaggeration factor (default `1.0`).
#' @param extent Optional length-4 numeric vector `c(xmin, xmax, ymin, ymax)`.
#' @param cmap Colormap name for illumination intensity (default `"Greys"`).
#' @param alpha Layer opacity in `(0, 1]` (default `1.0`).
#' @param geo Logical; reproject onto active geo axes via `plt_geo_raster()` when `TRUE`,
#'   otherwise render as a Cartesian heatmap.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' xs <- seq(-3, 3, length.out = 48)
#' ys <- seq(-3, 3, length.out = 48)
#' dem <- outer(ys, xs, function(y, x) 1200 * exp(-0.4 * (x^2 + y^2)) + 350 * sin(2 * x) * cos(1.5 * y))
#' fig <- plotato_figure(width = 5.6, height = 4.6) |>
#'   plt_hillshade(dem, azimuth_deg = 315, altitude_deg = 40, vert_exag = 0.02, cmap = "Greys") |>
#'   plt_format(title = "Volcanic Caldera Shaded Relief", xlabel = "Easting (km)", ylabel = "Northing (km)")
plt_hillshade <- function(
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
) {
  if (!is.matrix(elevation)) elevation <- as.matrix(elevation)
  nr <- nrow(elevation)
  nc <- ncol(elevation)
  if (nr < 2L || nc < 2L) {
    stop("`elevation` must have at least 2 rows and 2 columns.", call. = FALSE)
  }
  z <- elevation * as.numeric(vert_exag)
  dz_dy <- matrix(0.0, nrow = nr, ncol = nc)
  dz_dx <- matrix(0.0, nrow = nr, ncol = nc)
  dz_dy[1L, ] <- z[2L, ] - z[1L, ]
  dz_dy[nr, ] <- z[nr, ] - z[nr - 1L, ]
  if (nr > 2L) {
    dz_dy[2L:(nr - 1L), ] <- (z[3L:nr, , drop = FALSE] - z[1L:(nr - 2L), , drop = FALSE]) * 0.5
  }
  dz_dx[, 1L] <- z[, 2L] - z[, 1L]
  dz_dx[, nc] <- z[, nc] - z[, nc - 1L]
  if (nc > 2L) {
    dz_dx[, 2L:(nc - 1L)] <- (z[, 3L:nc, drop = FALSE] - z[, 1L:(nc - 2L), drop = FALSE]) * 0.5
  }
  slope <- atan(sqrt(dz_dx^2 + dz_dy^2))
  aspect <- atan2(-dz_dx, dz_dy)
  az <- (360.0 - as.numeric(azimuth_deg) + 90.0) * pi / 180.0
  alt <- as.numeric(altitude_deg) * pi / 180.0
  shade <- sin(alt) * cos(slope) + cos(alt) * sin(slope) * cos(az - aspect)
  shade <- pmax(0.0, pmin(1.0, shade))

  if (isTRUE(geo)) {
    ext <- if (is.null(extent)) c(-180.0, 180.0, -90.0, 90.0) else extent
    return(plt_geo_raster(
      fig,
      data = shade,
      ax = ax,
      extent = ext,
      cmap = cmap,
      vmin = 0.0,
      vmax = 1.0,
      alpha = alpha
    ))
  }
  plt_heatmap(
    fig,
    z = shade,
    ax = ax,
    cmap = cmap,
    vmin = 0.0,
    vmax = 1.0,
    extent = extent,
    origin_lower = FALSE,
    interpolation = "bilinear"
  )
}
