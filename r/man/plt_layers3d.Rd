\name{plt_layers3d}
\alias{plt_mesh}
\alias{plt_points3d}
\alias{plt_volume}
\alias{plt_isosurface}
\alias{plt_image_cube}
\title{Unified 3D Layers (Mesh, Point Clouds, Volumes, Isosurfaces) and 4D Image Cubes}
\description{
Attach unified v0.8.0 3D primitives (\code{LayerSpec::Mesh}, \code{LayerSpec::Points}, \code{LayerSpec::Volume}, \code{LayerSpec::Isosurface}) and 3D/4D image cubes (\code{LayerSpec::Cube}) to a \code{plotato_figure} using compact base64 little-endian binary payloads.
}
\usage{
plt_mesh(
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
)

plt_points3d(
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
)

plt_volume(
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
)

plt_isosurface(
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
)

plt_image_cube(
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
)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{positions}{Numeric matrix of shape \code{(N, 3)} holding vertex \code{[x, y, z]} coordinates.}
\item{indices}{Integer matrix of shape \code{(M, 3)} holding zero-based triangle vertex indices.}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{normals}{Optional numeric matrix of shape \code{(N, 3)} holding per-vertex surface normals.}
\item{values}{Optional numeric vector of length \code{N} mapped through \code{cmap} and \code{norm}.}
\item{color}{Optional solid color RGB/RGBA numeric vector of length 3 or 4 in \code{[0, 1]}.}
\item{cmap}{Colormap name used when \code{values} is supplied (default \code{"Viridis"}).}
\item{norm}{Scalar normalization (\code{"linear"} or \code{"log"}, default \code{"linear"}).}
\item{vmin}{Optional lower scalar window bound.}
\item{vmax}{Optional upper scalar window bound.}
\item{shading}{Surface shading model: \code{"smooth"}, \code{"flat"}, or \code{"unlit"} (default \code{"smooth"}).}
\item{alpha}{Global layer opacity in \code{[0, 1]} (default \code{1.0}).}
\item{label}{Optional legend label.}
\item{zorder}{Drawing z-order integer (default \code{0L}).}
\item{radius_pt}{Uniform disc radius in typographic points (default \code{3.0}).}
\item{radii_pt}{Optional numeric vector of length \code{N} giving per-point radii in points.}
\item{data}{3D numeric array of shape \code{(nz, ny, nx)}.}
\item{extent}{Optional numeric vector of 6 bounds \code{[xmin, xmax, ymin, ymax, zmin, zmax]}.}
\item{opacity}{Optional 2-column matrix of \code{(u, alpha)} opacity transfer points in \code{[0, 1]}.}
\item{mode}{Raymarching mode: \code{"alpha"}, \code{"mip"}, or \code{"shaded"} (default \code{"alpha"}).}
\item{quality}{Raymarching samples per voxel (default \code{2.0}).}
\item{levels}{Numeric vector of finite iso-value thresholds.}
\item{axis}{Slice normal axis: \code{"x"}, \code{"y"}, or \code{"z"} (default \code{"z"}).}
\item{index}{Zero-based spatial slice index along \code{axis} (default \code{0L}).}
\item{time}{Zero-based time index \code{t} (default \code{0L}).}
\item{interpolation}{Resampling filter: \code{"bilinear"} or \code{"nearest"} (default \code{"bilinear"}).}
}
\value{
Each 3D layer builder returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
grid <- seq(-1.0, 1.0, length.out = 12L)
vol <- array(0.0, dim = c(12L, 12L, 12L))
for (k in seq_along(grid)) {
  for (j in seq_along(grid)) {
    vol[k, j, ] <- exp(-3.0 * (grid^2 + grid[j]^2 + grid[k]^2))
  }
}
theta <- seq(0, 4 * pi, length.out = 90)
helix <- cbind(cos(theta), sin(theta), theta / (4 * pi))
fig <- plotato_figure(1L, 3L, width = 10.5, height = 3.6) |>
  plt_volume(vol, ax = 1L, extent = c(-1, 1, -1, 1, -1, 1), cmap = "Inferno",
    mode = "shaded") |>
  plt_isosurface(vol, levels = c(0.25, 0.55), ax = 2L,
    extent = c(-1, 1, -1, 1, -1, 1), cmap = "Viridis") |>
  plt_image_cube(vol, ax = 3L, extent = c(-1, 1, -1, 1, -1, 1), axis = "z",
    index = 5L, cmap = "Magma") |>
  plt_points3d(helix, ax = 2L, values = helix[, 3L], cmap = "Plasma",
    radius_pt = 2.5)
}
}
