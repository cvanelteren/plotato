\name{plt_layers3d}
\alias{plt_mesh}
\alias{plt_points3d}
\alias{plt_volume}
\alias{plt_isosurface}
\alias{plt_image_cube}
\title{Unified 3D Layers (Mesh, Point Clouds, Volumes, Isosurfaces) and 4D Image Cubes}
\description{
Attach unified v0.9 3D primitives (\code{LayerSpec::Mesh}, \code{LayerSpec::Points},
\code{LayerSpec::Volume}, \code{LayerSpec::Isosurface}) and 3D/4D image cubes
(\code{LayerSpec::Cube}) to a \code{plotato_figure} using compact base64 little-endian
binary payloads.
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
\item{positions}{Numeric matrix of shape \code{(N, 3)} holding \code{[x, y, z]} coordinates.}
\item{indices}{Integer matrix of shape \code{(M, 3)} holding zero-based triangle vertex indices.}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{normals}{Optional numeric matrix of shape \code{(N, 3)} holding per-vertex normals.}
\item{values}{Optional numeric vector of length \code{N} mapped through \code{cmap} and \code{norm}.}
\item{color}{Optional uniform RGB or RGBA numeric vector in \code{[0, 1]}.}
\item{cmap}{Colormap name resolved against Plotato built-in or registered colormaps.}
\item{norm}{Scalar normalization mode: \code{"linear"} or \code{"log"}.}
\item{vmin}{Optional explicit lower scalar normalization bound.}
\item{vmax}{Optional explicit upper scalar normalization bound.}
\item{shading}{Surface lighting model: \code{"smooth"}, \code{"flat"}, or \code{"unlit"}.}
\item{alpha}{Global layer opacity in \code{[0, 1]}.}
\item{label}{Optional legend label string.}
\item{zorder}{Drawing z-order integer.}
\item{radius_pt}{Uniform point-cloud disc radius in typographic points.}
\item{radii_pt}{Optional numeric vector of length \code{N} giving per-point radii in points.}
\item{data}{3D \code{(nz, ny, nx)} or 4D \code{(nt, nz, ny, nx)} numeric scalar array.}
\item{extent}{Optional 6-element numeric vector \code{[xmin, xmax, ymin, ymax, zmin, zmax]}.}
\item{opacity}{Optional 2-column matrix of \code{(u, alpha)} transfer control points in \code{[0, 1]}.}
\item{mode}{Volume raymarching mode: \code{"alpha"}, \code{"mip"}, or \code{"shaded"}.}
\item{quality}{Raymarching sampling rate in samples per voxel.}
\item{levels}{Numeric vector of finite iso-value thresholds.}
\item{axis}{Active slice normal axis: \code{"x"}, \code{"y"}, or \code{"z"}.}
\item{index}{Zero-based spatial slice index along \code{axis}.}
\item{time}{Zero-based time step index \code{t}.}
\item{interpolation}{Slice resampling filter: \code{"bilinear"} or \code{"nearest"}.}
}
\value{
Each builder function returns the modified \code{plotato_figure} invisibly.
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
fig <- plotato_figure(1L, 2L, width = 8.0, height = 3.8) |>
  plt_volume(vol, ax = 1L, extent = c(-1, 1, -1, 1, -1, 1), cmap = "Inferno", mode = "shaded") |>
  plt_image_cube(vol, ax = 2L, extent = c(-1, 1, -1, 1, -1, 1), axis = "z", index = 5L, cmap = "Magma")
}
}
