# Internal helper: pure base R RFC 4648 base64 encoder for raw byte vectors
layer3d_b64_encode <- function(raw_bytes) {
  n <- length(raw_bytes)
  if (n == 0L) {
    return("")
  }
  alphabet <- strsplit(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/",
    "",
    fixed = TRUE
  )[[1L]]
  ints <- as.integer(raw_bytes)
  rem <- n %% 3L
  pad <- if (rem == 0L) 0L else 3L - rem
  if (pad > 0L) {
    ints <- c(ints, rep.int(0L, pad))
  }
  m <- matrix(ints, nrow = 3L)
  b0 <- m[1L, ]
  b1 <- m[2L, ]
  b2 <- m[3L, ]
  c1 <- bitwShiftR(b0, 2L)
  c2 <- bitwOr(bitwShiftL(bitwAnd(b0, 3L), 4L), bitwShiftR(b1, 4L))
  c3 <- bitwOr(bitwShiftL(bitwAnd(b1, 15L), 2L), bitwShiftR(b2, 6L))
  c4 <- bitwAnd(b2, 63L)
  out_idx <- as.vector(rbind(c1, c2, c3, c4)) + 1L
  chars <- alphabet[out_idx]
  if (pad == 1L) {
    chars[length(chars)] <- "="
  } else if (pad == 2L) {
    chars[c(length(chars) - 1L, length(chars))] <- "="
  }
  paste0(chars, collapse = "")
}

layer3d_f32_b64 <- function(values) {
  raw_bytes <- writeBin(as.numeric(values), raw(), size = 4L, endian = "little")
  layer3d_b64_encode(raw_bytes)
}

layer3d_u32_b64 <- function(values) {
  iv <- as.integer(values)
  if (anyNA(iv) || any(iv < 0L)) {
    stop("Triangle indices must be non-negative integers.", call. = FALSE)
  }
  raw_bytes <- writeBin(iv, raw(), size = 4L, endian = "little")
  layer3d_b64_encode(raw_bytes)
}

layer3d_json_str <- function(s) {
  escaped <- gsub("\\\\", "\\\\\\\\", as.character(s))
  escaped <- gsub("\"", "\\\\\"", escaped, fixed = TRUE)
  paste0("\"", escaped, "\"")
}

layer3d_num_vec_json <- function(vals) {
  paste0("[", paste(formatC(as.numeric(vals), digits = 12L, format = "fg"), collapse = ","), "]")
}

layer3d_norm_json <- function(norm) {
  if (is.null(norm)) {
    return("\"Linear\"")
  }
  key <- tolower(trimws(as.character(norm)[1L]))
  if (key %in% c("linear", "lin")) {
    return("\"Linear\"")
  }
  if (key == "log") {
    return("\"Log\"")
  }
  stop(sprintf("Unsupported norm '%s'; expected 'linear' or 'log'.", norm), call. = FALSE)
}

layer3d_scalar_map_json <- function(cmap, norm, vmin, vmax) {
  parts <- c(
    paste0("\"colormap\":", layer3d_json_str(cmap)),
    paste0("\"norm\":", layer3d_norm_json(norm))
  )
  if (!is.null(vmin)) {
    parts <- c(parts, paste0("\"vmin\":", formatC(as.numeric(vmin), digits = 12L, format = "fg")))
  }
  if (!is.null(vmax)) {
    parts <- c(parts, paste0("\"vmax\":", formatC(as.numeric(vmax), digits = 12L, format = "fg")))
  }
  paste0("{", paste(parts, collapse = ","), "}")
}

layer3d_common_json <- function(label, alpha, zorder) {
  parts <- c(
    paste0("\"alpha\":", formatC(as.numeric(alpha), digits = 8L, format = "fg")),
    paste0("\"zorder\":", as.integer(zorder))
  )
  if (!is.null(label)) {
    parts <- c(parts, paste0("\"label\":", layer3d_json_str(label)))
  }
  paste0("{", paste(parts, collapse = ","), "}")
}

layer3d_extent6 <- function(extent, nx, ny, nz) {
  if (is.null(extent)) {
    return(c(0, as.numeric(nx), 0, as.numeric(ny), 0, as.numeric(nz)))
  }
  ext <- as.numeric(extent)
  if (length(ext) != 6L || any(!is.finite(ext)) ||
    ext[1L] >= ext[2L] || ext[3L] >= ext[4L] || ext[5L] >= ext[6L]) {
    stop("`extent` must be 6 finite numbers [xmin, xmax, ymin, ymax, zmin, zmax] with min < max.", call. = FALSE)
  }
  ext
}

layer3d_append <- function(fig, ax, layer_json) {
  ax0 <- resolve_ax(ax)
  patch <- paste0(
    "[{\"op\":\"add\",\"path\":\"/axes/",
    ax0,
    "/series/-\",\"value\":{\"Layer\":",
    layer_json,
    "}}]"
  )
  plt_apply_patch(fig, patch)
  invisible(fig)
}

#' Add an Indexed 3D Triangle Mesh Layer
#'
#' Attaches a unified v0.8.0 `LayerSpec::Mesh` using compact base64 little-endian
#' binary buffers without JSON array expansion.
#'
#' @param fig A `plotato_figure` object.
#' @param positions Numeric matrix of shape `(N, 3)` holding vertex `[x, y, z]` coordinates.
#' @param indices Integer matrix of shape `(M, 3)` holding zero-based triangle vertex indices.
#' @param ax 1-based subplot index (default `1L`).
#' @param normals Optional numeric matrix of shape `(N, 3)` holding per-vertex surface normals.
#' @param values Optional numeric vector of length `N` mapped through `cmap` and `norm`.
#' @param color Optional solid color RGB/RGBA numeric vector of length 3 or 4 in `[0, 1]`.
#' @param cmap Colormap name used when `values` is supplied (default `"Viridis"`).
#' @param norm Scalar normalization (`"linear"` or `"log"`, default `"linear"`).
#' @param vmin Optional lower scalar window bound.
#' @param vmax Optional upper scalar window bound.
#' @param shading Surface shading model: `"smooth"`, `"flat"`, or `"unlit"` (default `"smooth"`).
#' @param alpha Global layer opacity in `[0, 1]` (default `1.0`).
#' @param label Optional legend label.
#' @param zorder Drawing z-order integer (default `0L`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' verts <- matrix(c(0, 0, 0, 1, 0, 0.2, 0.4, 1, 0.8, 0.2, 0.3, 1.1), ncol = 3L, byrow = TRUE)
#' tris <- matrix(c(0L, 1L, 2L, 0L, 1L, 3L, 1L, 2L, 3L, 0L, 2L, 3L), ncol = 3L, byrow = TRUE)
#' fig <- plotato_figure(width = 5.2, height = 4.2) |>
#'   plt_mesh(verts, tris, values = verts[, 3L], cmap = "Viridis", shading = "smooth", label = "Tetrahedron") |>
#'   plt_format(title = "Indexed 3D Triangle Mesh")
plt_mesh <- function(
  fig,
  positions,
  indices,
  ax = 1L,
  normals = NULL,
  values = NULL,
  color = NULL,
  cmap = "Viridis",
  norm = "linear",
  vmin = NULL,
  vmax = NULL,
  shading = "smooth",
  alpha = 1.0,
  label = NULL,
  zorder = 0L
) {
  pos <- as.matrix(positions)
  idx <- as.matrix(indices)
  if (ncol(pos) != 3L || nrow(pos) < 1L) {
    stop("`positions` must be a non-empty (N, 3) matrix.", call. = FALSE)
  }
  if (ncol(idx) != 3L || nrow(idx) < 1L) {
    stop("`indices` must be a non-empty (M, 3) matrix.", call. = FALSE)
  }
  pos_flat <- as.vector(t(pos))
  idx_flat <- as.vector(t(idx))
  parts <- c(
    "\"kind\":\"mesh\"",
    paste0("\"positions\":", layer3d_json_str(layer3d_f32_b64(pos_flat))),
    paste0("\"indices\":", layer3d_json_str(layer3d_u32_b64(idx_flat))),
    paste0("\"shading\":", layer3d_json_str(tolower(trimws(shading)))),
    paste0("\"common\":", layer3d_common_json(label, alpha, zorder))
  )
  if (!is.null(normals)) {
    nrm <- as.matrix(normals)
    if (!identical(dim(nrm), dim(pos))) {
      stop("`normals` dimensions must match `positions`.", call. = FALSE)
    }
    parts <- c(parts, paste0("\"normals\":", layer3d_json_str(layer3d_f32_b64(as.vector(t(nrm))))))
  }
  if (!is.null(values)) {
    if (length(values) != nrow(pos)) {
      stop("`values` length must match the number of mesh vertices.", call. = FALSE)
    }
    color_json <- paste0(
      "{\"mode\":\"mapped\",\"values\":",
      layer3d_json_str(layer3d_f32_b64(values)),
      ",\"map\":",
      layer3d_scalar_map_json(cmap, norm, vmin, vmax),
      "}"
    )
  } else {
    rgba <- if (is.null(color)) c(0.231, 0.510, 0.965, 1.0) else as.numeric(color)
    if (length(rgba) == 3L) rgba <- c(rgba, 1.0)
    color_json <- sprintf(
      "{\"mode\":\"solid\",\"color\":{\"r\":%.6f,\"g\":%.6f,\"b\":%.6f,\"a\":%.6f}}",
      rgba[1L], rgba[2L], rgba[3L], rgba[4L]
    )
  }
  parts <- c(parts, paste0("\"color\":", color_json))
  layer3d_append(fig, ax, paste0("{", paste(parts, collapse = ","), "}"))
}

#' Add an Instanced 3D Point Cloud Layer
#'
#' Attaches a unified v0.8.0 `LayerSpec::Points` rendered as screen-space point-size discs.
#'
#' @param fig A `plotato_figure` object.
#' @param positions Numeric matrix of shape `(N, 3)` holding point `[x, y, z]` coordinates.
#' @param ax 1-based subplot index (default `1L`).
#' @param values Optional numeric vector of length `N` mapped through `cmap` and `norm`.
#' @param color Optional solid color RGB/RGBA numeric vector of length 3 or 4 in `[0, 1]`.
#' @param cmap Colormap name used when `values` is supplied (default `"Viridis"`).
#' @param norm Scalar normalization (`"linear"` or `"log"`, default `"linear"`).
#' @param vmin Optional lower scalar window bound.
#' @param vmax Optional upper scalar window bound.
#' @param radius_pt Uniform disc radius in typographic points (default `3.0`).
#' @param radii_pt Optional numeric vector of length `N` giving per-point radii in points.
#' @param alpha Global layer opacity in `[0, 1]` (default `1.0`).
#' @param label Optional legend label.
#' @param zorder Drawing z-order integer (default `0L`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' t <- seq(0, 6 * pi, length.out = 120)
#' pts <- cbind(cos(t), sin(t), t / (6 * pi))
#' fig <- plotato_figure(width = 5.2, height = 4.2) |>
#'   plt_points3d(pts, values = pts[, 3L], cmap = "Plasma", radius_pt = 2.8, label = "Helical trace") |>
#'   plt_format(title = "3D Helical Point Cloud")
plt_points3d <- function(
  fig,
  positions,
  ax = 1L,
  values = NULL,
  color = NULL,
  cmap = "Viridis",
  norm = "linear",
  vmin = NULL,
  vmax = NULL,
  radius_pt = 3.0,
  radii_pt = NULL,
  alpha = 1.0,
  label = NULL,
  zorder = 0L
) {
  pos <- as.matrix(positions)
  if (ncol(pos) != 3L || nrow(pos) < 1L) {
    stop("`positions` must be a non-empty (N, 3) matrix.", call. = FALSE)
  }
  parts <- c(
    "\"kind\":\"points\"",
    paste0("\"positions\":", layer3d_json_str(layer3d_f32_b64(as.vector(t(pos))))),
    paste0("\"radius_pt\":", formatC(as.numeric(radius_pt), digits = 8L, format = "fg")),
    paste0("\"common\":", layer3d_common_json(label, alpha, zorder))
  )
  if (!is.null(radii_pt)) {
    if (length(radii_pt) != nrow(pos)) {
      stop("`radii_pt` length must match the number of points.", call. = FALSE)
    }
    parts <- c(parts, paste0("\"radii_pt\":", layer3d_json_str(layer3d_f32_b64(radii_pt))))
  }
  if (!is.null(values)) {
    if (length(values) != nrow(pos)) {
      stop("`values` length must match the number of points.", call. = FALSE)
    }
    color_json <- paste0(
      "{\"mode\":\"mapped\",\"values\":",
      layer3d_json_str(layer3d_f32_b64(values)),
      ",\"map\":",
      layer3d_scalar_map_json(cmap, norm, vmin, vmax),
      "}"
    )
  } else {
    rgba <- if (is.null(color)) c(0.231, 0.510, 0.965, 1.0) else as.numeric(color)
    if (length(rgba) == 3L) rgba <- c(rgba, 1.0)
    color_json <- sprintf(
      "{\"mode\":\"solid\",\"color\":{\"r\":%.6f,\"g\":%.6f,\"b\":%.6f,\"a\":%.6f}}",
      rgba[1L], rgba[2L], rgba[3L], rgba[4L]
    )
  }
  parts <- c(parts, paste0("\"color\":", color_json))
  layer3d_append(fig, ax, paste0("{", paste(parts, collapse = ","), "}"))
}

#' Add a 3D Volumetric Scalar Field Layer
#'
#' Attaches a unified v0.8.0 `LayerSpec::Volume` from a 3D array of shape `(nz, ny, nx)`.
#'
#' @param fig A `plotato_figure` object.
#' @param data 3D numeric array of shape `(nz, ny, nx)`.
#' @param ax 1-based subplot index (default `1L`).
#' @param extent Optional numeric vector of 6 bounds `[xmin, xmax, ymin, ymax, zmin, zmax]`.
#' @param cmap Colormap name (default `"Viridis"`).
#' @param norm Scalar normalization (`"linear"` or `"log"`, default `"linear"`).
#' @param vmin Optional lower scalar window bound.
#' @param vmax Optional upper scalar window bound.
#' @param opacity Optional 2-column matrix of `(u, alpha)` opacity transfer points in `[0, 1]`.
#' @param mode Raymarching mode: `"alpha"`, `"mip"`, or `"shaded"` (default `"alpha"`).
#' @param quality Raymarching samples per voxel (default `2.0`).
#' @param alpha Global layer opacity in `[0, 1]` (default `1.0`).
#' @param label Optional legend label.
#' @param zorder Drawing z-order integer (default `0L`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' g <- seq(-1.0, 1.0, length.out = 12L)
#' vol <- array(0.0, dim = c(12L, 12L, 12L))
#' for (k in seq_along(g)) {
#'   for (j in seq_along(g)) {
#'     vol[k, j, ] <- exp(-3.0 * (g^2 + g[j]^2 + g[k]^2))
#'   }
#' }
#' fig <- plotato_figure(width = 5.4, height = 4.2) |>
#'   plt_volume(vol, extent = c(-1, 1, -1, 1, -1, 1), cmap = "Inferno", mode = "shaded", label = "Electron cloud")
plt_volume <- function(
  fig,
  data,
  ax = 1L,
  extent = NULL,
  cmap = "Viridis",
  norm = "linear",
  vmin = NULL,
  vmax = NULL,
  opacity = NULL,
  mode = "alpha",
  quality = 2.0,
  alpha = 1.0,
  label = NULL,
  zorder = 0L
) {
  d <- dim(data)
  if (is.null(d) || length(d) != 3L || any(d < 1L)) {
    stop("`data` must be a non-empty 3D array with dimensions (nz, ny, nx).", call. = FALSE)
  }
  nz <- d[1L]
  ny <- d[2L]
  nx <- d[3L]
  # Convert R column-major [z, y, x] to row-major [z][y][x]
  flat <- as.vector(aperm(data, c(3L, 2L, 1L)))
  ext <- layer3d_extent6(extent, nx, ny, nz)
  op_mat <- if (is.null(opacity)) matrix(c(0, 1, 0, 1), nrow = 2L, ncol = 2L) else as.matrix(opacity)
  op_json <- paste0(
    "[",
    paste(
      vapply(seq_len(nrow(op_mat)), function(i) layer3d_num_vec_json(op_mat[i, 1:2]), character(1L)),
      collapse = ","
    ),
    "]"
  )
  data_json <- paste0(
    "{\"values\":", layer3d_json_str(layer3d_f32_b64(flat)),
    ",\"dims\":[", nx, ",", ny, ",", nz, "]",
    ",\"extent\":", layer3d_num_vec_json(ext), "}"
  )
  parts <- c(
    "\"kind\":\"volume\"",
    paste0("\"data\":", data_json),
    paste0("\"map\":", layer3d_scalar_map_json(cmap, norm, vmin, vmax)),
    paste0("\"opacity\":", op_json),
    paste0("\"mode\":", layer3d_json_str(tolower(trimws(mode)))),
    paste0("\"quality\":", formatC(as.numeric(quality), digits = 8L, format = "fg")),
    paste0("\"common\":", layer3d_common_json(label, alpha, zorder))
  )
  layer3d_append(fig, ax, paste0("{", paste(parts, collapse = ","), "}"))
}

#' Add a 3D Marching-Cubes Isosurface Layer
#'
#' Attaches a unified v0.8.0 `LayerSpec::Isosurface` from a 3D array of shape `(nz, ny, nx)`.
#'
#' @param fig A `plotato_figure` object.
#' @param data 3D numeric array of shape `(nz, ny, nx)`.
#' @param levels Numeric vector of finite iso-value thresholds.
#' @param ax 1-based subplot index (default `1L`).
#' @param extent Optional numeric vector of 6 bounds `[xmin, xmax, ymin, ymax, zmin, zmax]`.
#' @param cmap Colormap name used to color iso-levels (default `"Viridis"`).
#' @param norm Scalar normalization (`"linear"` or `"log"`, default `"linear"`).
#' @param vmin Optional lower scalar bound for level coloring.
#' @param vmax Optional upper scalar bound for level coloring.
#' @param shading Surface shading model: `"smooth"`, `"flat"`, or `"unlit"` (default `"smooth"`).
#' @param alpha Global layer opacity in `[0, 1]` (default `1.0`).
#' @param label Optional legend label.
#' @param zorder Drawing z-order integer (default `0L`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' g <- seq(-2.0, 2.0, length.out = 12L)
#' field <- array(0.0, dim = c(12L, 12L, 12L))
#' for (k in seq_along(g)) {
#'   for (j in seq_along(g)) {
#'     field[k, j, ] <- sin(g) * cos(g[j]) + sin(g[j]) * cos(g[k]) + sin(g[k]) * cos(g)
#'   }
#' }
#' fig <- plotato_figure(width = 5.4, height = 4.2) |>
#'   plt_isosurface(field, levels = c(-0.4, 0.4), extent = c(-2, 2, -2, 2, -2, 2), cmap = "RdBu_r", label = "Gyroid")
plt_isosurface <- function(
  fig,
  data,
  levels,
  ax = 1L,
  extent = NULL,
  cmap = "Viridis",
  norm = "linear",
  vmin = NULL,
  vmax = NULL,
  shading = "smooth",
  alpha = 1.0,
  label = NULL,
  zorder = 0L
) {
  d <- dim(data)
  if (is.null(d) || length(d) != 3L || any(d < 1L)) {
    stop("`data` must be a non-empty 3D array with dimensions (nz, ny, nx).", call. = FALSE)
  }
  lvls <- as.numeric(levels)
  if (length(lvls) < 1L || any(!is.finite(lvls))) {
    stop("`levels` must be a non-empty numeric vector of finite thresholds.", call. = FALSE)
  }
  nz <- d[1L]
  ny <- d[2L]
  nx <- d[3L]
  flat <- as.vector(aperm(data, c(3L, 2L, 1L)))
  ext <- layer3d_extent6(extent, nx, ny, nz)
  data_json <- paste0(
    "{\"values\":", layer3d_json_str(layer3d_f32_b64(flat)),
    ",\"dims\":[", nx, ",", ny, ",", nz, "]",
    ",\"extent\":", layer3d_num_vec_json(ext), "}"
  )
  color_json <- paste0(
    "{\"mode\":\"mapped\",\"values\":\"\",",
    "\"map\":", layer3d_scalar_map_json(cmap, norm, vmin, vmax), "}"
  )
  parts <- c(
    "\"kind\":\"isosurface\"",
    paste0("\"data\":", data_json),
    paste0("\"levels\":", layer3d_num_vec_json(lvls)),
    paste0("\"color\":", color_json),
    paste0("\"shading\":", layer3d_json_str(tolower(trimws(shading)))),
    paste0("\"common\":", layer3d_common_json(label, alpha, zorder))
  )
  layer3d_append(fig, ax, paste0("{", paste(parts, collapse = ","), "}"))
}

#' Add a 3D or 4D Image Cube Slice Layer
#'
#' Attaches a unified v0.8.0 `LayerSpec::Cube` viewed through a 2D `SliceView` plane.
#'
#' @param fig A `plotato_figure` object.
#' @param data 3D `(nz, ny, nx)` or 4D `(nt, nz, ny, nx)` numeric array.
#' @param ax 1-based subplot index (default `1L`).
#' @param extent Optional numeric vector of 6 bounds `[xmin, xmax, ymin, ymax, zmin, zmax]`.
#' @param axis Slice normal axis: `"x"`, `"y"`, or `"z"` (default `"z"`).
#' @param index Zero-based spatial slice index along `axis` (default `0L`).
#' @param time Zero-based time index `t` (default `0L`).
#' @param cmap Colormap name shared across slices (default `"Viridis"`).
#' @param norm Scalar normalization (`"linear"` or `"log"`, default `"linear"`).
#' @param vmin Optional explicit lower scalar limit (`NULL` uses whole-cube auto bounds).
#' @param vmax Optional explicit upper scalar limit (`NULL` uses whole-cube auto bounds).
#' @param interpolation Resampling filter: `"bilinear"` or `"nearest"` (default `"bilinear"`).
#' @param alpha Global layer opacity in `[0, 1]` (default `1.0`).
#' @param label Optional legend label.
#' @param zorder Drawing z-order integer (default `0L`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' g <- seq(-1.0, 1.0, length.out = 10L)
#' cube <- array(0.0, dim = c(3L, 6L, 10L, 10L))
#' for (tt in 1:3) {
#'   for (k in 1:6) {
#'     cube[tt, k, , ] <- outer(g, g, function(y, x) exp(-2.5 * (x^2 + y^2)) * (0.6 + 0.15 * tt + 0.08 * k))
#'   }
#' }
#' fig <- plotato_figure(width = 5.2, height = 4.2) |>
#'   plt_image_cube(cube, extent = c(-1, 1, -1, 1, -1, 1), axis = "z", index = 2L, time = 1L, cmap = "Magma")
plt_image_cube <- function(
  fig,
  data,
  ax = 1L,
  extent = NULL,
  axis = "z",
  index = 0L,
  time = 0L,
  cmap = "Viridis",
  norm = "linear",
  vmin = NULL,
  vmax = NULL,
  interpolation = "bilinear",
  alpha = 1.0,
  label = NULL,
  zorder = 0L
) {
  d <- dim(data)
  if (is.null(d) || !(length(d) %in% c(3L, 4L)) || any(d < 1L)) {
    stop("`data` must be a non-empty 3D (nz, ny, nx) or 4D (nt, nz, ny, nx) array.", call. = FALSE)
  }
  if (length(d) == 3L) {
    nt <- 1L
    nz <- d[1L]
    ny <- d[2L]
    nx <- d[3L]
    flat <- as.vector(aperm(data, c(3L, 2L, 1L)))
  } else {
    nt <- d[1L]
    nz <- d[2L]
    ny <- d[3L]
    nx <- d[4L]
    flat <- as.vector(aperm(data, c(4L, 3L, 2L, 1L)))
  }
  ext <- layer3d_extent6(extent, nx, ny, nz)
  axis_k <- tolower(trimws(as.character(axis)[1L]))
  interp_k <- tolower(trimws(as.character(interpolation)[1L]))
  interp_serde <- if (interp_k %in% c("nearest", "none")) "Nearest" else "Bilinear"
  parts <- c(
    "\"kind\":\"cube\"",
    paste0("\"data\":", layer3d_json_str(layer3d_f32_b64(flat))),
    paste0("\"dims\":[", nt, ",", nz, ",", ny, ",", nx, "]"),
    paste0("\"extent\":", layer3d_num_vec_json(ext)),
    paste0(
      "\"view\":{\"axis\":", layer3d_json_str(axis_k),
      ",\"index\":", as.integer(index),
      ",\"time\":", as.integer(time), "}"
    ),
    paste0("\"map\":", layer3d_scalar_map_json(cmap, norm, vmin, vmax)),
    paste0("\"interpolation\":", layer3d_json_str(interp_serde)),
    paste0("\"common\":", layer3d_common_json(label, alpha, zorder))
  )
  layer3d_append(fig, ax, paste0("{", paste(parts, collapse = ","), "}"))
}
