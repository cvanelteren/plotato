#' Geographic Projections, Basemaps, Choropleths, Rasters, and Cartographic Overlays
#'
#' Pipe-friendly R interface to Plotato's 51 built-in map projections,
#' Natural Earth country choropleths, GeoJSON choropleths, inverse-projected
#' geographic rasters, hillshade relief, great circles, Tissot indicatrices,
#' wind barbs, North arrows, and geodesic scalebars.
#'
#' @param fig A `plotato_figure` object.
#' @param projection Canonical projection name (see `plt_geo_projections()`), e.g.
#'   `"robinson"`, `"mollweide"`, `"orthographic"`, `"natural_earth"`, `"spilhaus"`, `"healpix"`.
#' @param ax 1-based subplot index (default `1L`).
#' @param center_lon Optional central longitude in degrees (`NaN` for projection default).
#' @param center_lat Optional central latitude in degrees (`NaN` for projection default).
#'
#' @return The modified `plotato_figure`, invisibly.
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

#' @rdname plt_geo_axes
#' @param preset Basemap preset name (`"physical"`, `"dark"`, `"minimal"`,
#'   `"voyager"`, `"ocean"`, `"blueprint"`).
plt_basemap <- function(fig, preset = "physical", ax = 1L) {
  .Call(C_plotato_set_basemap, assert_figure(fig), resolve_ax(ax), as.character(preset))
  invisible(fig)
}

#' @rdname plt_geo_axes
#' @param codes Character vector of ISO-A3, ISO-A2, or country names.
#' @param values Numeric vector of country values (same length as `codes`).
#' @param cmap Colormap name (default `"Viridis"`).
#' @param vmin,vmax Optional color scale limits (`NaN` for auto).
#' @param missing_color Optional fill color for missing countries.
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

#' @rdname plt_geo_axes
#' @param geojson Character scalar containing a GeoJSON document.
#' @param value_property Feature property name containing numeric values.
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

#' @rdname plt_geo_axes
#' @param data Numeric 2D matrix (`nrows x ncols`, row 1 = `lat_max` north-up).
#' @param extent Length-4 numeric vector `c(lon_min, lon_max, lat_min, lat_max)`.
#' @param interp Resampling interpolation (`"bilinear"` or `"nearest"`).
#' @param nodata Optional sentinel nodata value (`NaN` disables sentinel masking).
#' @param out_rows,out_cols Output projected raster grid dimensions (`0L` for default `256 x 512`).
#' @param alpha Layer opacity in `(0, 1]`.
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

#' @rdname plt_geo_axes
#' @param lon0,lat0 Start longitude and latitude in degrees.
#' @param lon1,lat1 End longitude and latitude in degrees.
#' @param color Optional stroke/fill color string.
#' @param linewidth Line width in points (`0` for default).
#' @param n_arrows Number of directional arrowheads along the great circle.
#' @param label Optional legend label.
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

#' @rdname plt_geo_axes
#' @param lons,lats Numeric vectors of longitudes and latitudes in degrees.
#' @param radius_km Spherical circle radius in kilometers.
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

#' @rdname plt_geo_axes
#' @param x,y Axes-fraction anchor coordinates in `[0, 1]`.
#' @param size Widget size fraction (`0` for default `0.11`).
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

#' @rdname plt_geo_axes
#' @param length_km Explicit scalebar distance in km (`0` for auto-selection).
#' @param units Distance units (`"km"` or `"mi"`).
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

#' @rdname plt_geo_axes
#' @param lon,lat Numeric vectors of longitudes and latitudes in degrees.
#' @param marker Optional marker symbol.
#' @param c Optional scalar values mapped through `cmap`.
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

#' @rdname plt_geo_axes
#' @param linestyle Optional line style (`"-"`, `"--"`, `"-."`, `":"`).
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

#' @rdname plt_geo_axes
#' @param z Numeric 2D matrix (`length(lat) x length(lon)`).
#' @param levels Optional explicit contour levels.
#' @param n_levels Number of automatic contour levels.
#' @param extend Contour extension mode (`"neither"`, `"min"`, `"max"`, `"both"`).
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

#' @rdname plt_geo_axes
#' @param u,v Wind vector components (same length as `lon` and `lat`).
#' @param length_pt Wind barb shaft length in points.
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

#' @rdname plt_geo_axes
#' @param elevation Numeric 2D elevation matrix (`nrows x ncols`).
#' @param azimuth_deg Light source azimuth in degrees clockwise from north (default `315`).
#' @param altitude_deg Light source altitude angle in degrees above horizon (default `45`).
#' @param vert_exag Vertical exaggeration factor (default `1.0`).
#' @param geo Logical; reproject onto active geo axes via `plt_geo_raster()` when `TRUE`,
#'   otherwise render as a Cartesian heatmap.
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
