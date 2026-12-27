#' Configure a Ternary Simplex Coordinate Frame
#'
#' Sets up an equilateral three-component ternary diagram on subplot `ax` with
#' interior gridlines, tick divisions, and optional vertex component labels.
#'
#' @param fig A `plotato_figure` object.
#' @param ax 1-based subplot index (default `1L`).
#' @param scale Ternary sum scale (`1.0` for fractions or `100.0` for percent).
#' @param nticks Number of ternary grid ticks (`5L` default).
#' @param tlabel Optional top vertex component label.
#' @param llabel Optional bottom-left vertex component label.
#' @param rlabel Optional bottom-right vertex component label.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' fig <- plotato_figure(width = 5.2, height = 4.6) |>
#'   plt_ternary(scale = 100, nticks = 5L, tlabel = "SiO2 (%)", llabel = "Al2O3 (%)", rlabel = "CaO (%)") |>
#'   plt_ternary_scatter(c(55, 42, 65, 35), c(20, 33, 15, 25), c(25, 25, 20, 40), color = "#1b6ca8", size = 44) |>
#'   plt_format(title = "Silicate Slag Composition")
plt_ternary <- function(
  fig,
  ax = 1L,
  scale = 1.0,
  nticks = 5L,
  tlabel = NULL,
  llabel = NULL,
  rlabel = NULL
) {
  .Call(
    C_plotato_set_ternary,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(scale),
    as.integer(nticks),
    tlabel,
    llabel,
    rlabel
  )
  invisible(fig)
}

#' Plot Barycentric Scatter Points on a Ternary Simplex
#'
#' Projects `(t, l, r)` three-component observations onto an equilateral ternary
#' diagram configured with `plt_ternary()`.
#'
#' @param fig A `plotato_figure` object.
#' @param t Top vertex component coordinate vector.
#' @param l Bottom-left vertex component coordinate vector matching `length(t)`.
#' @param r Bottom-right vertex component coordinate vector matching `length(t)`.
#' @param ax 1-based subplot index (default `1L`).
#' @param color Optional marker color string.
#' @param size Marker area in `pt^2` (`0` for default).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' sand <- c(0.65, 0.45, 0.30, 0.20, 0.52)
#' silt <- c(0.20, 0.35, 0.45, 0.30, 0.28)
#' clay <- c(0.15, 0.20, 0.25, 0.50, 0.20)
#' fig <- plotato_figure(width = 5.2, height = 4.6) |>
#'   plt_ternary(scale = 1.0, tlabel = "Sand", llabel = "Silt", rlabel = "Clay") |>
#'   plt_ternary_scatter(sand, silt, clay, color = "#d95f02", size = 48) |>
#'   plt_format(title = "USDA Soil Texture Samples")
plt_ternary_scatter <- function(fig, t, l, r, ax = 1L, color = NULL, size = 0.0) {
  .Call(
    C_plotato_add_ternary_scatter,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(t),
    as.numeric(l),
    as.numeric(r),
    color,
    as.numeric(size)
  )
  invisible(fig)
}

#' Configure a Structural Geology Stereonet Grid
#'
#' Draws a lower-hemisphere equal-area (`"schmidt"`) or equal-angle (`"wulff"`)
#' stereographic projection net with configurable angular grid spacing.
#'
#' @param fig A `plotato_figure` object.
#' @param ax 1-based subplot index (default `1L`).
#' @param kind Projection kind (`"schmidt"` equal-area or `"wulff"` equal-angle).
#' @param grid_spacing_deg Stereonet grid spacing in degrees (default `10`).
#' @param show_cardinals Logical; show N/E/S/W cardinal labels.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' fig <- plotato_figure(width = 5.0, height = 5.0) |>
#'   plt_stereonet_grid(kind = "schmidt", grid_spacing_deg = 15, show_cardinals = TRUE) |>
#'   plt_stereonet_planes(c(35, 120, 215), c(42, 68, 30), color = "#1b6ca8", linewidth = 1.4) |>
#'   plt_format(title = "Fault Plane Orientations (Schmidt Net)")
plt_stereonet_grid <- function(
  fig,
  ax = 1L,
  kind = "schmidt",
  grid_spacing_deg = 10.0,
  show_cardinals = TRUE
) {
  .Call(
    C_plotato_add_stereonet_grid,
    assert_figure(fig),
    resolve_ax(ax),
    kind,
    as.numeric(grid_spacing_deg),
    isTRUE(show_cardinals)
  )
  invisible(fig)
}

#' Project Geological Planes onto a Stereonet
#'
#' Projects planar structures defined by right-hand-rule strike and dip angles
#' as great-circle arcs onto a lower-hemisphere stereonet.
#'
#' @param fig A `plotato_figure` object.
#' @param strikes_deg Numeric vector of plane strike azimuths in degrees (`0..360`).
#' @param dips_deg Numeric vector of plane dip angles in degrees (`0..90`).
#' @param ax 1-based subplot index (default `1L`).
#' @param kind Projection kind (`"schmidt"` or `"wulff"`).
#' @param color Optional arc stroke color string.
#' @param linewidth Line width in points (`0` for default).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' strikes <- c(25, 32, 41, 145, 152)
#' dips <- c(48, 54, 51, 62, 58)
#' fig <- plotato_figure(width = 5.0, height = 5.0) |>
#'   plt_stereonet_grid(kind = "schmidt") |>
#'   plt_stereonet_planes(strikes, dips, kind = "schmidt", color = "#c0392b", linewidth = 1.4) |>
#'   plt_format(title = "Conjugate Joint Sets")
plt_stereonet_planes <- function(
  fig,
  strikes_deg,
  dips_deg,
  ax = 1L,
  kind = "schmidt",
  color = NULL,
  linewidth = 0.0
) {
  .Call(
    C_plotato_add_stereonet_planes,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(strikes_deg),
    as.numeric(dips_deg),
    kind,
    color,
    as.numeric(linewidth)
  )
  invisible(fig)
}

#' Project Linear Poles or Lineations onto a Stereonet
#'
#' Projects `(trends_deg, plunges_deg)` linear orientations onto a
#' lower-hemisphere stereonet.
#'
#' @param fig A `plotato_figure` object.
#' @param trends_deg Numeric vector of lineation trend azimuths in degrees.
#' @param plunges_deg Numeric vector of lineation plunge angles in degrees (`0..90`).
#' @param ax 1-based subplot index (default `1L`).
#' @param kind Projection kind (`"schmidt"` or `"wulff"`).
#' @param color Optional marker color string.
#' @param marker_size Marker area in `pt^2` (`0` for default).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' trends <- c(118, 124, 131, 295, 304, 312)
#' plunges <- c(38, 42, 35, 28, 33, 30)
#' fig <- plotato_figure(width = 5.0, height = 5.0) |>
#'   plt_stereonet_grid(kind = "schmidt") |>
#'   plt_stereonet_poles(trends, plunges, color = "#1b6ca8", marker_size = 42) |>
#'   plt_format(title = "Bedding Poles to Fold Limbs")
plt_stereonet_poles <- function(
  fig,
  trends_deg,
  plunges_deg,
  ax = 1L,
  kind = "schmidt",
  color = NULL,
  marker_size = 0.0
) {
  .Call(
    C_plotato_add_stereonet_poles,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(trends_deg),
    as.numeric(plunges_deg),
    kind,
    color,
    as.numeric(marker_size)
  )
  invisible(fig)
}

#' Project a Small-Circle Cone onto a Stereonet
#'
#' Draws a stereonet small circle of angular radius `half_angle_deg` centered
#' on axis `(trend_deg, plunge_deg)` (useful for paleomagnetic alpha-95 cones).
#'
#' @param fig A `plotato_figure` object.
#' @param trend_deg Small-circle center trend azimuth in degrees.
#' @param plunge_deg Small-circle center plunge angle in degrees.
#' @param half_angle_deg Small-circle cone half-angle in degrees.
#' @param ax 1-based subplot index (default `1L`).
#' @param kind Projection kind (`"schmidt"` or `"wulff"`).
#' @param color Optional stroke color string.
#' @param linewidth Line width in points (`0` for default).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' fig <- plotato_figure(width = 5.0, height = 5.0) |>
#'   plt_stereonet_grid(kind = "schmidt") |>
#'   plt_stereonet_poles(142, 48, color = "#1b6ca8", marker_size = 50) |>
#'   plt_stereonet_small_circle(142, 48, 12, kind = "schmidt", color = "#c0392b", linewidth = 1.5) |>
#'   plt_format(title = "Paleomagnetic Alpha-95 Confidence Cone")
plt_stereonet_small_circle <- function(
  fig,
  trend_deg,
  plunge_deg,
  half_angle_deg,
  ax = 1L,
  kind = "schmidt",
  color = NULL,
  linewidth = 0.0
) {
  .Call(
    C_plotato_add_stereonet_small_circle,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(trend_deg),
    as.numeric(plunge_deg),
    as.numeric(half_angle_deg),
    kind,
    color,
    as.numeric(linewidth)
  )
  invisible(fig)
}

#' Plot a Cubic EBSD Inverse Pole Figure (IPF) Standard Triangle
#'
#' Folds crystal directions `dirs` into the fundamental cubic `[001]-[101]-[111]`
#' stereographic triangle with optional standard IPF RGB orientation coloring.
#'
#' @param fig A `plotato_figure` object.
#' @param dirs Numeric `n x 3` matrix of crystal direction vectors `[h, k, l]`.
#' @param ax 1-based subplot index (default `1L`).
#' @param kind Projection mode (`"equal_area"`, `"schmidt"`, or `"wulff"`).
#' @param show_grid Logical; draw IPF angular reference gridlines.
#' @param color_by_ipf Logical; color points by cubic IPF RGB key.
#' @param color Optional uniform marker color when `color_by_ipf = FALSE`.
#' @param marker_size Marker area in `pt^2` (`0` for default).
#' @param labels Optional character vector of per-grain labels.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' dirs <- matrix(c(0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 2, 3, 2, 1, 4), ncol = 3L, byrow = TRUE)
#' fig <- plotato_figure(width = 5.2, height = 4.4) |>
#'   plt_ipf_triangle(dirs, kind = "wulff", show_grid = TRUE, color_by_ipf = TRUE, marker_size = 52) |>
#'   plt_format(title = "FCC Rolled Texture (Cubic IPF)")
plt_ipf_triangle <- function(
  fig,
  dirs,
  ax = 1L,
  kind = "equal_area",
  show_grid = TRUE,
  color_by_ipf = TRUE,
  color = NULL,
  marker_size = 0.0,
  labels = NULL
) {
  if (!is.matrix(dirs)) dirs <- as.matrix(dirs)
  if (ncol(dirs) != 3L) {
    stop("`dirs` must be an n x 3 numeric matrix of crystal direction vectors.", call. = FALSE)
  }
  .Call(
    C_plotato_add_ipf_triangle,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(t(dirs)),
    as.integer(nrow(dirs)),
    kind,
    isTRUE(show_grid),
    isTRUE(color_by_ipf),
    color,
    as.numeric(marker_size),
    if (is.null(labels)) NULL else as.character(labels)
  )
  invisible(fig)
}

#' Configure an RF/Microwave Smith Chart Grid
#'
#' Draws constant-resistance circles and constant-reactance arcs on subplot
#' `ax`, with optional admittance overlay and concentric VSWR circles.
#'
#' @param fig A `plotato_figure` object.
#' @param ax 1-based subplot index (default `1L`).
#' @param show_admittance Logical; overlay constant-conductance and susceptance curves.
#' @param show_vswr Logical; overlay concentric constant-VSWR reference circles.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' theta <- seq(-1.1, 1.3, length.out = 60)
#' zr <- 50 + 18 * cos(theta)
#' zi <- 35 * sin(theta)
#' fig <- plotato_figure(width = 5.2, height = 5.2) |>
#'   plt_smith_grid(show_admittance = TRUE, show_vswr = TRUE) |>
#'   plt_smith_impedance(zr, zi, z0 = 50, color = "#c0392b", label = "Antenna S11") |>
#'   plt_format(title = "50-Ohm RF Matching Network")
plt_smith_grid <- function(fig, ax = 1L, show_admittance = FALSE, show_vswr = FALSE) {
  .Call(
    C_plotato_add_smith_grid,
    assert_figure(fig),
    resolve_ax(ax),
    isTRUE(show_admittance),
    isTRUE(show_vswr)
  )
  invisible(fig)
}

#' Plot Complex Impedance on a Smith Chart
#'
#' Maps complex impedance `(z_real, z_imag)` normalized by `z0` into reflection
#' coefficient space and traces the impedance sweep on a Smith Chart.
#'
#' @param fig A `plotato_figure` object.
#' @param z_real Numeric vector of real resistance values in ohms.
#' @param z_imag Numeric vector of imaginary reactance values in ohms matching `length(z_real)`.
#' @param ax 1-based subplot index (default `1L`).
#' @param z0 Reference characteristic impedance in ohms (default `50`).
#' @param color Optional trace color string.
#' @param linewidth Line width in points (`0` for default).
#' @param label Optional legend label.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' theta <- seq(-1.2, 1.4, length.out = 70)
#' r_ohm <- 48 + 12 * cos(theta)
#' x_ohm <- 45 * theta
#' fig <- plotato_figure(width = 5.2, height = 5.2) |>
#'   plt_smith_grid(show_vswr = TRUE) |>
#'   plt_smith_impedance(r_ohm, x_ohm, z0 = 50, color = "#1b6ca8", linewidth = 2.0, label = "L-match") |>
#'   plt_format(title = "Impedance Trajectory (1-3 GHz)")
plt_smith_impedance <- function(
  fig,
  z_real,
  z_imag,
  ax = 1L,
  z0 = 50.0,
  color = NULL,
  linewidth = 0.0,
  label = NULL
) {
  .Call(
    C_plotato_add_smith_impedance,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(z_real),
    as.numeric(z_imag),
    as.numeric(z0),
    color,
    as.numeric(linewidth),
    label
  )
  invisible(fig)
}

#' Configure a Skew-T Log-P Atmospheric Thermodynamic Grid
#'
#' Draws skewed isotherms, logarithmic pressure isobars, dry adiabats, moist
#' adiabats, and saturation mixing-ratio lines on subplot `ax`.
#'
#' @param fig A `plotato_figure` object.
#' @param ax 1-based subplot index (default `1L`).
#' @param p_top Upper atmospheric pressure limit in hPa (`NaN` for default `100`).
#' @param p_bottom Surface pressure limit in hPa (`NaN` for default `1050`).
#' @param tmin Left surface temperature bound in degrees C (`NaN` for default `-40`).
#' @param tmax Right surface temperature bound in degrees C (`NaN` for default `50`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' p <- c(1000, 925, 850, 700, 500, 300, 200)
#' t_c <- c(26, 20.5, 15.2, 4.8, -14.5, -40.2, -56.0)
#' td_c <- c(21, 16.0, 10.5, -2.0, -25.0, -52.0, -68.0)
#' fig <- plotato_figure(width = 5.8, height = 5.8) |>
#'   plt_skewt_grid(p_top = 150, p_bottom = 1020, tmin = -35, tmax = 45) |>
#'   plt_skewt_sounding(p, t_c, dewpoint_c = td_c, show_parcel = TRUE, shade_cape_cin = TRUE) |>
#'   plt_format(title = "Radiosonde Atmospheric Sounding")
plt_skewt_grid <- function(fig, ax = 1L, p_top = NaN, p_bottom = NaN, tmin = NaN, tmax = NaN) {
  .Call(
    C_plotato_add_skewt_grid,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(p_top),
    as.numeric(p_bottom),
    as.numeric(tmin),
    as.numeric(tmax)
  )
  invisible(fig)
}

#' Plot an Atmospheric Sounding Profile on a Skew-T Log-P Diagram
#'
#' Traces vertical environmental temperature and optional dewpoint profiles with
#' surface parcel ascent and CAPE/CIN buoyancy shading.
#'
#' @param fig A `plotato_figure` object.
#' @param pressure_hpa Numeric vector of pressure levels in hPa.
#' @param temp_c Numeric vector of air temperatures in degrees C.
#' @param dewpoint_c Optional numeric vector of dewpoint temperatures in degrees C.
#' @param ax 1-based subplot index (default `1L`).
#' @param show_parcel Logical; draw lifted surface parcel profile.
#' @param shade_cape_cin Logical; shade CAPE and CIN buoyancy regions.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' p <- c(1005, 925, 850, 700, 500, 400, 300, 200)
#' t_c <- c(28, 22, 16.5, 5.2, -13.0, -26.5, -42.0, -57.5)
#' td_c <- c(22.5, 17.5, 11.8, -1.5, -24.0, -39.0, -54.0, -69.0)
#' fig <- plotato_figure(width = 5.8, height = 5.8) |>
#'   plt_skewt_grid() |>
#'   plt_skewt_sounding(p, t_c, dewpoint_c = td_c, show_parcel = TRUE, shade_cape_cin = TRUE) |>
#'   plt_format(title = "Convective Sounding (CAPE / CIN)")
plt_skewt_sounding <- function(
  fig,
  pressure_hpa,
  temp_c,
  dewpoint_c = NULL,
  ax = 1L,
  show_parcel = TRUE,
  shade_cape_cin = TRUE
) {
  .Call(
    C_plotato_add_skewt_sounding,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(pressure_hpa),
    as.numeric(temp_c),
    if (is.null(dewpoint_c)) NULL else as.numeric(dewpoint_c),
    isTRUE(show_parcel),
    isTRUE(shade_cape_cin)
  )
  invisible(fig)
}

#' Configure a Poincare Hyperbolic Unit-Disk Grid
#'
#' Sets up a Poincare disk coordinate frame with optional concentric hyperbolic
#' distance rings and regular `{p, q}` tessellations.
#'
#' @param fig A `plotato_figure` object.
#' @param ax 1-based subplot index (default `1L`).
#' @param show_rings Logical; draw concentric hyperbolic distance rings.
#' @param tiling_p Polygon vertex count `p` for `{p, q}` tiling (`0L` disables).
#' @param tiling_q Vertex degree `q` for `{p, q}` tiling (`0L` disables).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' fig <- plotato_figure(width = 5.0, height = 5.0) |>
#'   plt_poincare_grid(show_rings = TRUE, tiling_p = 7L, tiling_q = 3L) |>
#'   plt_poincare_nodes(c(0, 0.35, -0.35, 0), c(0, 0.25, 0.25, -0.45), labels = c("Root", "A", "B", "C")) |>
#'   plt_format(title = "Hyperbolic {7, 3} Tiling")
plt_poincare_grid <- function(fig, ax = 1L, show_rings = TRUE, tiling_p = 0L, tiling_q = 0L) {
  .Call(
    C_plotato_add_poincare_grid,
    assert_figure(fig),
    resolve_ax(ax),
    isTRUE(show_rings),
    as.integer(tiling_p),
    as.integer(tiling_q)
  )
  invisible(fig)
}

#' Plot Hyperbolic Geodesic Arcs in the Poincare Disk
#'
#' Draws exact orthogonal circular geodesic arcs connecting endpoint pairs inside
#' the Poincare unit disk.
#'
#' @param fig A `plotato_figure` object.
#' @param edges Numeric `n_edges x 4` matrix `[x0, y0, x1, y1]` inside the unit disk.
#' @param ax 1-based subplot index (default `1L`).
#' @param color Optional arc stroke color string.
#' @param linewidth Line width in points (`0` for default).
#' @param alpha Opacity in `(0, 1]`.
#' @param label Optional legend label.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' edges <- matrix(c(0, 0, 0.45, 0.25, 0, 0, -0.45, 0.25, 0.45, 0.25, 0.72, 0.42), ncol = 4L, byrow = TRUE)
#' fig <- plotato_figure(width = 5.0, height = 5.0) |>
#'   plt_poincare_grid(show_rings = TRUE) |>
#'   plt_poincare_geodesics(edges, color = "#2b5b84", linewidth = 1.5, label = "Hierarchy") |>
#'   plt_format(title = "Hyperbolic Tree Embedding")
plt_poincare_geodesics <- function(
  fig,
  edges,
  ax = 1L,
  color = NULL,
  linewidth = 0.0,
  alpha = 0.0,
  label = NULL
) {
  if (!is.matrix(edges)) edges <- as.matrix(edges)
  if (ncol(edges) != 4L) {
    stop("`edges` must be an n_edges x 4 numeric matrix [x0, y0, x1, y1].", call. = FALSE)
  }
  .Call(
    C_plotato_add_poincare_geodesics,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(t(edges)),
    as.integer(nrow(edges)),
    color,
    as.numeric(linewidth),
    as.numeric(alpha),
    label
  )
  invisible(fig)
}

#' Plot Embedded Nodes in the Poincare Disk
#'
#' Places point markers and optional labels inside the Poincare unit disk,
#' optionally scaling marker area by the local hyperbolic conformal factor.
#'
#' @param fig A `plotato_figure` object.
#' @param x Numeric vector of horizontal coordinates inside the unit disk.
#' @param y Numeric vector of vertical coordinates inside the unit disk.
#' @param ax 1-based subplot index (default `1L`).
#' @param labels Optional character vector of node labels.
#' @param color Optional marker color string.
#' @param marker_size Base marker area in `pt^2` (`0` for default).
#' @param scale_by_conformal Logical; scale marker areas by the conformal factor `(1 - r^2)`.
#' @param label Optional legend label.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' xs <- c(0.0, 0.42, -0.42, 0.68, -0.68)
#' ys <- c(0.0, 0.24, 0.24, -0.35, -0.35)
#' fig <- plotato_figure(width = 5.0, height = 5.0) |>
#'   plt_poincare_grid(show_rings = TRUE) |>
#'   plt_poincare_nodes(xs, ys, labels = c("Root", "Clade 1", "Clade 2", "Leaf A", "Leaf B"), scale_by_conformal = TRUE) |>
#'   plt_format(title = "Poincare Embedding Nodes")
plt_poincare_nodes <- function(
  fig,
  x,
  y,
  ax = 1L,
  labels = NULL,
  color = NULL,
  marker_size = 0.0,
  scale_by_conformal = TRUE,
  label = NULL
) {
  .Call(
    C_plotato_add_poincare_nodes,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(x),
    as.numeric(y),
    if (is.null(labels)) NULL else as.character(labels),
    color,
    as.numeric(marker_size),
    isTRUE(scale_by_conformal),
    label
  )
  invisible(fig)
}

#' Configure a 3D Quaternary Composition Tetrahedron Frame
#'
#' Draws an orthographic 3D-projected regular tetrahedron frame for
#' four-component compositional data.
#'
#' @param fig A `plotato_figure` object.
#' @param ax 1-based subplot index (default `1L`).
#' @param azim_deg 3D camera azimuth angle in degrees (default `35`).
#' @param elev_deg 3D camera elevation angle in degrees (default `22`).
#' @param label_a First tetrahedron vertex label.
#' @param label_b Second tetrahedron vertex label.
#' @param label_c Third tetrahedron vertex label.
#' @param label_d Fourth tetrahedron vertex label.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' fig <- plotato_figure(width = 5.4, height = 4.8) |>
#'   plt_quaternary_frame(azim_deg = 35, elev_deg = 22, label_a = "Fe", label_b = "Cr", label_c = "Ni", label_d = "Mo") |>
#'   plt_quaternary_scatter(c(0.60, 0.50, 0.40), c(0.20, 0.25, 0.30), c(0.15, 0.15, 0.20), c(0.05, 0.10, 0.10), color = "#1b6ca8") |>
#'   plt_format(title = "Quaternary Superalloy Composition")
plt_quaternary_frame <- function(
  fig,
  ax = 1L,
  azim_deg = 35.0,
  elev_deg = 22.0,
  label_a = "A",
  label_b = "B",
  label_c = "C",
  label_d = "D"
) {
  .Call(
    C_plotato_add_quaternary_frame,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(azim_deg),
    as.numeric(elev_deg),
    label_a,
    label_b,
    label_c,
    label_d
  )
  invisible(fig)
}

#' Plot Depth-Sorted Scatter Points Inside a Quaternary Tetrahedron
#'
#' Projects four-component `(a, b, c, d)` compositions into the 3D tetrahedron
#' configured by `plt_quaternary_frame()`.
#'
#' @param fig A `plotato_figure` object.
#' @param a First component composition vector.
#' @param b Second component composition vector matching `length(a)`.
#' @param c Third component composition vector matching `length(a)`.
#' @param d Fourth component composition vector matching `length(a)`.
#' @param ax 1-based subplot index (default `1L`).
#' @param azim_deg Camera azimuth angle in degrees (should match `plt_quaternary_frame()`).
#' @param elev_deg Camera elevation angle in degrees (should match `plt_quaternary_frame()`).
#' @param color Optional marker color string.
#' @param marker_size Marker area in `pt^2` (`0` for default).
#' @param label Optional legend label.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' a <- c(0.45, 0.52, 0.38, 0.41)
#' b <- c(0.22, 0.18, 0.25, 0.20)
#' c_comp <- c(0.23, 0.20, 0.27, 0.24)
#' d_comp <- c(0.10, 0.10, 0.10, 0.15)
#' fig <- plotato_figure(width = 5.4, height = 4.8) |>
#'   plt_quaternary_frame(label_a = "SiO2", label_b = "Al2O3", label_c = "CaO", label_d = "MgO") |>
#'   plt_quaternary_scatter(a, b, c_comp, d_comp, color = "#d95f02", marker_size = 44) |>
#'   plt_format(title = "Basaltic Melt Compositions")
plt_quaternary_scatter <- function(
  fig,
  a,
  b,
  c,
  d,
  ax = 1L,
  azim_deg = 35.0,
  elev_deg = 22.0,
  color = NULL,
  marker_size = 0.0,
  label = NULL
) {
  .Call(
    C_plotato_add_quaternary_scatter,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(a),
    as.numeric(b),
    as.numeric(c),
    as.numeric(d),
    as.numeric(azim_deg),
    as.numeric(elev_deg),
    color,
    as.numeric(marker_size),
    label
  )
  invisible(fig)
}

#' Plot a 3D Compositional Path Inside a Quaternary Tetrahedron
#'
#' Connects sequential four-component `(a, b, c, d)` states as a projected 3D
#' trajectory inside a quaternary composition tetrahedron.
#'
#' @param fig A `plotato_figure` object.
#' @param a First component composition vector along the path.
#' @param b Second component composition vector matching `length(a)`.
#' @param c Third component composition vector matching `length(a)`.
#' @param d Fourth component composition vector matching `length(a)`.
#' @param ax 1-based subplot index (default `1L`).
#' @param azim_deg Camera azimuth angle in degrees (default `35`).
#' @param elev_deg Camera elevation angle in degrees (default `22`).
#' @param color Optional line color string.
#' @param linewidth Line width in points (`0` for default).
#' @param label Optional legend label.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' s <- seq(0, 1, length.out = 25)
#' fig <- plotato_figure(width = 5.4, height = 4.8) |>
#'   plt_quaternary_frame(label_a = "A", label_b = "B", label_c = "C", label_d = "D") |>
#'   plt_quaternary_line(0.6 - 0.3 * s, 0.2 + 0.2 * s, 0.1 + 0.1 * s, rep(0.1, 25L), color = "#1b9e77", linewidth = 2.0) |>
#'   plt_format(title = "Quaternary Mixing Trajectory")
plt_quaternary_line <- function(
  fig,
  a,
  b,
  c,
  d,
  ax = 1L,
  azim_deg = 35.0,
  elev_deg = 22.0,
  color = NULL,
  linewidth = 0.0,
  label = NULL
) {
  .Call(
    C_plotato_add_quaternary_line,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(a),
    as.numeric(b),
    as.numeric(c),
    as.numeric(d),
    as.numeric(azim_deg),
    as.numeric(elev_deg),
    color,
    as.numeric(linewidth),
    label
  )
  invisible(fig)
}

#' Add a Reaction Coordinate or Jablonski Energy-Level Diagram
#'
#' Renders horizontal energy states, connecting reaction-pathway curves, and
#' optional activation-barrier brackets from a JSON specification.
#'
#' @param fig A `plotato_figure` object.
#' @param spec_json Character scalar JSON specification defining `states` or `pathways` and energy units.
#' @param ax 1-based subplot index (default `1L`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' spec <- paste0(
#'   '{"units":"kcal/mol","show_zero_line":true,"states":[',
#'   '{"label":"Reactants","energy":0.0},{"label":"TS1","energy":18.4},',
#'   '{"label":"Int","energy":6.2},{"label":"TS2","energy":14.1},{"label":"Products","energy":-9.5}]}'
#' )
#' fig <- plotato_figure(width = 6.2, height = 3.8) |>
#'   plt_energy_diagram(spec) |>
#'   plt_format(title = "Catalytic Cycle Free-Energy Profile", xlabel = "Reaction coordinate")
plt_energy_diagram <- function(fig, spec_json, ax = 1L) {
  .Call(C_plotato_add_energy_diagram, assert_figure(fig), resolve_ax(ax), as.character(spec_json))
  invisible(fig)
}

#' Add a 1D Nuclear Magnetic Resonance (NMR) Spectrum
#'
#' Plots chemical shift `(ppm, intensity)` with IUPAC decreasing chemical-shift
#' orientation and optional automatic peak picking.
#'
#' @param fig A `plotato_figure` object.
#' @param ppm Chemical shift vector in parts per million (ppm).
#' @param intensity Spectral signal intensity vector matching `length(ppm)`.
#' @param ax 1-based subplot index (default `1L`).
#' @param invert_x Logical; invert chemical shift x-axis per IUPAC convention.
#' @param auto_pick_peaks Logical; annotate prominent NMR peaks.
#' @param color Optional trace color string.
#' @param linewidth Line width in points (`0` for default).
#' @param label Optional legend label.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' ppm <- seq(0.5, 5.0, length.out = 400)
#' lor <- function(x, x0, g, h) h / (1 + ((x - x0) / g)^2)
#' sig <- lor(ppm, 1.24, 0.03, 1.0) + lor(ppm, 3.68, 0.035, 0.72) + lor(ppm, 2.61, 0.04, 0.45)
#' fig <- plotato_figure(width = 6.2, height = 3.4) |>
#'   plt_nmr_spectrum(ppm, sig, invert_x = TRUE, auto_pick_peaks = TRUE, color = "#1b6ca8", label = "Ethanol 1H") |>
#'   plt_format(title = "1H NMR Spectrum (400 MHz)", xlabel = "Chemical shift (ppm)", ylabel = "Intensity (AU)")
plt_nmr_spectrum <- function(
  fig,
  ppm,
  intensity,
  ax = 1L,
  invert_x = TRUE,
  auto_pick_peaks = TRUE,
  color = NULL,
  linewidth = 0.0,
  label = NULL
) {
  .Call(
    C_plotato_add_nmr_spectrum,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(ppm),
    as.numeric(intensity),
    isTRUE(invert_x),
    isTRUE(auto_pick_peaks),
    color,
    as.numeric(linewidth),
    label
  )
  invisible(fig)
}

#' Add an FTIR Infrared Spectroscopy Spectrum
#'
#' Plots percent transmittance or absorbance against wavenumber (`cm^-1`) with
#' standard descending wavenumber axis and optional functional-group bands.
#'
#' @param fig A `plotato_figure` object.
#' @param wavenumber_cm1 Wavenumber vector in `cm^-1`.
#' @param response Transmittance (%) or absorbance vector matching `length(wavenumber_cm1)`.
#' @param ax 1-based subplot index (default `1L`).
#' @param transmittance Logical; `TRUE` for transmittance, `FALSE` for absorbance.
#' @param show_bands Logical; overlay diagnostic functional-group bands.
#' @param color Optional trace color string.
#' @param linewidth Line width in points (`0` for default).
#' @param label Optional legend label.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' wn <- seq(400, 4000, length.out = 400)
#' trans <- 96 - 48 * exp(-((wn - 1715) / 35)^2) - 36 * exp(-((wn - 3350) / 130)^2)
#' fig <- plotato_figure(width = 6.4, height = 3.5) |>
#'   plt_ir_spectrum(wn, trans, transmittance = TRUE, show_bands = TRUE, color = "#2b5b84", label = "Carboxylic acid") |>
#'   plt_format(title = "FTIR Transmittance Spectrum", xlabel = "Wavenumber (cm^-1)", ylabel = "Transmittance (%)")
plt_ir_spectrum <- function(
  fig,
  wavenumber_cm1,
  response,
  ax = 1L,
  transmittance = TRUE,
  show_bands = TRUE,
  color = NULL,
  linewidth = 0.0,
  label = NULL
) {
  .Call(
    C_plotato_add_ir_spectrum,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(wavenumber_cm1),
    as.numeric(response),
    isTRUE(transmittance),
    isTRUE(show_bands),
    color,
    as.numeric(linewidth),
    label
  )
  invisible(fig)
}

#' Add a Head-to-Tail Tandem Mass Spectrometry (MS/MS) Mirror Plot
#'
#' Compares an experimental query MS2 spectrum (top) against an inverted
#' reference library spectrum (bottom) with matched-peak annotations and
#' spectral cosine similarity badge.
#'
#' @param fig A `plotato_figure` object.
#' @param query_mz Numeric vector of query fragment m/z values.
#' @param query_int Numeric vector of query fragment intensities.
#' @param ref_mz Numeric vector of reference fragment m/z values.
#' @param ref_int Numeric vector of reference fragment intensities.
#' @param ax 1-based subplot index (default `1L`).
#' @param mz_tolerance Peak matching m/z tolerance (`0` for default).
#' @param show_cosine_badge Logical; show spectral cosine similarity badge.
#' @param show_peak_labels Logical; label major matched fragment peaks.
#' @param query_label Optional label for the top query spectrum.
#' @param ref_label Optional label for the bottom reference spectrum.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' qmz <- c(110.07, 138.06, 152.08, 195.09)
#' qint <- c(28, 64, 42, 100)
#' rmz <- c(110.07, 138.07, 152.08, 195.09)
#' rint <- c(30, 61, 39, 100)
#' fig <- plotato_figure(width = 6.2, height = 3.8) |>
#'   plt_ms_mirror(qmz, qint, rmz, rint, mz_tolerance = 0.02, query_label = "Sample MS2", ref_label = "Library") |>
#'   plt_format(title = "Caffeine MS/MS Spectral Match", xlabel = "m/z", ylabel = "Relative intensity (%)")
plt_ms_mirror <- function(
  fig,
  query_mz,
  query_int,
  ref_mz,
  ref_int,
  ax = 1L,
  mz_tolerance = 0.05,
  show_cosine_badge = TRUE,
  show_peak_labels = TRUE,
  query_label = NULL,
  ref_label = NULL
) {
  .Call(
    C_plotato_add_ms_mirror,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(query_mz),
    as.numeric(query_int),
    as.numeric(ref_mz),
    as.numeric(ref_int),
    as.numeric(mz_tolerance),
    isTRUE(show_cosine_badge),
    isTRUE(show_peak_labels),
    query_label,
    ref_label
  )
  invisible(fig)
}

#' Add an Electrochemical Cyclic Voltammogram
#'
#' Plots electrode current versus potential following IUPAC (`iupac = TRUE`) or
#' US conventions with automatic anodic/cathodic redox peak detection.
#'
#' @param fig A `plotato_figure` object.
#' @param potential Electrode potential vector (V).
#' @param current Measured Faradaic current vector matching `length(potential)`.
#' @param ax 1-based subplot index (default `1L`).
#' @param iupac Logical; use IUPAC plotting convention.
#' @param detect_peaks Logical; annotate anodic and cathodic redox peaks.
#' @param color Optional curve color string.
#' @param linewidth Line width in points (`0` for default).
#' @param label Optional legend label.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' fwd <- seq(-0.2, 0.8, length.out = 90)
#' rev_e <- rev(fwd)
#' pot <- c(fwd, rev_e)
#' cur <- c(42 * exp(-((fwd - 0.34) / 0.11)^2) + 3 * fwd, -38 * exp(-((rev_e - 0.27) / 0.11)^2) - 2)
#' fig <- plotato_figure(width = 5.8, height = 3.8) |>
#'   plt_cyclic_voltammetry(pot, cur, iupac = TRUE, detect_peaks = TRUE, label = "50 mV/s") |>
#'   plt_format(title = "Ferrocene Redox Couple", xlabel = "Potential (V vs Ag/AgCl)", ylabel = "Current (uA)")
plt_cyclic_voltammetry <- function(
  fig,
  potential,
  current,
  ax = 1L,
  iupac = TRUE,
  detect_peaks = TRUE,
  color = NULL,
  linewidth = 0.0,
  label = NULL
) {
  .Call(
    C_plotato_add_cyclic_voltammetry,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(potential),
    as.numeric(current),
    isTRUE(iupac),
    isTRUE(detect_peaks),
    color,
    as.numeric(linewidth),
    label
  )
  invisible(fig)
}

#' Add an EIS Nyquist Complex Impedance Diagram
#'
#' Plots real impedance `Z'` against `-Z''` on equal-aspect axes with optional
#' Randles equivalent-circuit semicircle fitting.
#'
#' @param fig A `plotato_figure` object.
#' @param z_real Real impedance component `Z'` in ohms.
#' @param z_imag Imaginary impedance component `Z''` in ohms.
#' @param ax 1-based subplot index (default `1L`).
#' @param fit_randles Logical; overlay a Randles equivalent-circuit semicircle fit.
#' @param color Optional trace color string.
#' @param marker_size Marker size in points (`0` for default).
#' @param label Optional legend label.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' freqs <- 10^seq(-1, 5, length.out = 45)
#' w <- 2 * pi * freqs
#' z <- 12 + 85 / (1 + 1i * w * 85 * 2.5e-5)
#' fig <- plotato_figure(width = 5.4, height = 4.4) |>
#'   plt_nyquist(Re(z), Im(z), fit_randles = TRUE, color = "#1b6ca8", label = "Cell A") |>
#'   plt_format(title = "EIS Nyquist Spectrum", xlabel = "Z' (Ohm)", ylabel = "-Z'' (Ohm)")
plt_nyquist <- function(
  fig,
  z_real,
  z_imag,
  ax = 1L,
  fit_randles = TRUE,
  color = NULL,
  marker_size = 0.0,
  label = NULL
) {
  .Call(
    C_plotato_add_nyquist,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(z_real),
    as.numeric(z_imag),
    isTRUE(fit_randles),
    color,
    as.numeric(marker_size),
    label
  )
  invisible(fig)
}

#' Add an EIS Bode Magnitude Curve
#'
#' Plots impedance magnitude `|Z|` against excitation frequency on log-log axes.
#'
#' @param fig A `plotato_figure` object.
#' @param frequencies Excitation frequency vector in Hz.
#' @param z_real Real impedance component `Z'` in ohms.
#' @param z_imag Imaginary impedance component `Z''` in ohms.
#' @param ax 1-based subplot index (default `1L`).
#' @param color Optional trace color string.
#' @param linewidth Line width in points (`0` for default).
#' @param label Optional legend label.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' freqs <- 10^seq(-1, 5, length.out = 50)
#' z <- 10 + 90 / (1 + 1i * 2 * pi * freqs * 90 * 2e-5)
#' fig <- plotato_figure(width = 5.8, height = 3.4) |>
#'   plt_bode_magnitude(freqs, Re(z), Im(z), color = "#1b6ca8", label = "Randles cell") |>
#'   plt_format(title = "EIS Bode Magnitude", xlabel = "Frequency (Hz)", ylabel = "|Z| (Ohm)")
plt_bode_magnitude <- function(
  fig,
  frequencies,
  z_real,
  z_imag,
  ax = 1L,
  color = NULL,
  linewidth = 0.0,
  label = NULL
) {
  .Call(
    C_plotato_add_bode_magnitude,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(frequencies),
    as.numeric(z_real),
    as.numeric(z_imag),
    color,
    as.numeric(linewidth),
    label
  )
  invisible(fig)
}

#' Add an EIS Bode Phase Curve
#'
#' Plots impedance phase angle (in degrees) against logarithmic excitation
#' frequency with an optional 45-degree Warburg diffusion reference line.
#'
#' @param fig A `plotato_figure` object.
#' @param frequencies Excitation frequency vector in Hz.
#' @param z_real Real impedance component `Z'` in ohms.
#' @param z_imag Imaginary impedance component `Z''` in ohms.
#' @param ax 1-based subplot index (default `1L`).
#' @param negate_phase Logical; plot `-phase` positive upward on the y-axis.
#' @param show_45deg_line Logical; draw a 45-degree reference line.
#' @param color Optional trace color string.
#' @param linewidth Line width in points (`0` for default).
#' @param label Optional legend label.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' freqs <- 10^seq(-1, 5, length.out = 50)
#' z <- 10 + 90 / (1 + 1i * 2 * pi * freqs * 90 * 2e-5)
#' fig <- plotato_figure(width = 5.8, height = 3.4) |>
#'   plt_bode_phase(freqs, Re(z), Im(z), show_45deg_line = TRUE, color = "#d95f02", label = "Phase") |>
#'   plt_format(title = "EIS Bode Phase", xlabel = "Frequency (Hz)", ylabel = "-Phase (deg)")
plt_bode_phase <- function(
  fig,
  frequencies,
  z_real,
  z_imag,
  ax = 1L,
  negate_phase = TRUE,
  show_45deg_line = TRUE,
  color = NULL,
  linewidth = 0.0,
  label = NULL
) {
  .Call(
    C_plotato_add_bode_phase,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(frequencies),
    as.numeric(z_real),
    as.numeric(z_imag),
    isTRUE(negate_phase),
    isTRUE(show_45deg_line),
    color,
    as.numeric(linewidth),
    label
  )
  invisible(fig)
}

#' Add an Arrhenius Kinetics Linear Regression Plot
#'
#' Regresses `ln(k)` (or `log10(k)`) against `1000 / T` to estimate activation
#' energy `Ea`, with optional 95% confidence band and secondary top Celsius axis.
#'
#' @param fig A `plotato_figure` object.
#' @param temperatures_k Absolute temperature vector in Kelvin.
#' @param rate_constants Positive reaction rate constants matching `length(temperatures_k)`.
#' @param ax 1-based subplot index (default `1L`).
#' @param log10_mode Logical; use `log10(k)` instead of natural log `ln(k)`.
#' @param show_confidence_band Logical; draw 95% regression confidence band.
#' @param show_celsius_top Logical; add secondary Celsius top axis.
#' @param color Optional line and marker color string.
#' @param label Optional legend label.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' temps <- c(298, 313, 328, 343, 358, 373)
#' rates <- 2.5e9 * exp(-62000 / (8.314 * temps))
#' fig <- plotato_figure(width = 5.8, height = 3.8) |>
#'   plt_arrhenius(temps, rates, show_confidence_band = TRUE, show_celsius_top = TRUE, label = "Hydrolysis") |>
#'   plt_format(title = "Arrhenius Activation Energy Fit", xlabel = "1000 / T (K^-1)", ylabel = "ln(k)")
plt_arrhenius <- function(
  fig,
  temperatures_k,
  rate_constants,
  ax = 1L,
  log10_mode = FALSE,
  show_confidence_band = TRUE,
  show_celsius_top = TRUE,
  color = NULL,
  label = NULL
) {
  .Call(
    C_plotato_add_arrhenius,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(temperatures_k),
    as.numeric(rate_constants),
    isTRUE(log10_mode),
    isTRUE(show_confidence_band),
    isTRUE(show_celsius_top),
    color,
    label
  )
  invisible(fig)
}

#' Add an Isothermal Binary Phase Tie-Line with Lever-Rule Brackets
#'
#' Draws a horizontal tie-line connecting equilibrium phase compositions
#' `x_alpha` and `x_beta` at `temperature` with lever-rule fraction annotations
#' around bulk composition `x0`.
#'
#' @param fig A `plotato_figure` object.
#' @param x_alpha Left phase boundary composition.
#' @param x_beta Right phase boundary composition.
#' @param temperature Isotherm temperature coordinate.
#' @param x0 Overall alloy/mixture composition between `x_alpha` and `x_beta`.
#' @param ax 1-based subplot index (default `1L`).
#' @param alpha_name Optional label for the left phase boundary.
#' @param beta_name Optional label for the right phase boundary.
#' @param show_brackets Logical; show lever-rule phase fraction brackets.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' comp <- seq(0, 1, length.out = 80)
#' fig <- plotato_figure(width = 5.6, height = 3.8) |>
#'   plt_plot(comp, 600 + 320 * comp - 120 * comp^2, color = "#1b6ca8", label = "Liquidus") |>
#'   plt_plot(comp, 600 + 120 * comp + 80 * comp^2, color = "#c0392b", label = "Solidus") |>
#'   plt_tie_line(0.28, 0.66, 720, 0.45, alpha_name = "L", beta_name = "alpha", show_brackets = TRUE) |>
#'   plt_format(title = "Binary Alloy Lever Rule", xlabel = "Mole fraction B", ylabel = "Temperature (K)")
plt_tie_line <- function(
  fig,
  x_alpha,
  x_beta,
  temperature,
  x0,
  ax = 1L,
  alpha_name = NULL,
  beta_name = NULL,
  show_brackets = TRUE
) {
  .Call(
    C_plotato_add_tie_line,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(x_alpha),
    as.numeric(x_beta),
    as.numeric(temperature),
    as.numeric(x0),
    alpha_name,
    beta_name,
    isTRUE(show_brackets)
  )
  invisible(fig)
}

#' Render a Built-In 2D Skeletal Chemical Structure
#'
#' Draws a built-in publication-style 2D skeletal molecule (`"water"`,
#' `"benzene"`, `"caffeine"`, or `"aspirin"`) either filling subplot `ax` or
#' inside an inset box `(x, y, width, height)`.
#'
#' @param fig A `plotato_figure` object.
#' @param name Built-in molecule preset name (`"water"`, `"benzene"`, `"caffeine"`, `"aspirin"`).
#' @param ax 1-based subplot index (default `1L`).
#' @param x Inset lower-left x anchor (`0` for full-axes layout).
#' @param y Inset lower-left y anchor (`0` for full-axes layout).
#' @param width Optional inset width (`0` for full-axes layout).
#' @param height Optional inset height (`0` for full-axes layout).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' fig <- plotato_figure(1L, 2L, width = 7.2, height = 3.4) |>
#'   plt_molecule2d("caffeine", ax = 1L) |>
#'   plt_molecule2d("aspirin", ax = 2L) |>
#'   plt_format(ax = 1L, title = "Caffeine") |>
#'   plt_format(ax = 2L, title = "Aspirin")
plt_molecule2d <- function(fig, name, ax = 1L, x = 0.0, y = 0.0, width = 0.0, height = 0.0) {
  .Call(
    C_plotato_add_molecule2d_preset,
    assert_figure(fig),
    resolve_ax(ax),
    as.character(name),
    as.numeric(x),
    as.numeric(y),
    as.numeric(width),
    as.numeric(height)
  )
  invisible(fig)
}
