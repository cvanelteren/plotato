#' Scientific Coordinate Systems, Projections, and Chemistry / Spectroscopy Plots
#'
#' Pipe-friendly R wrappers for ternary simplexes, structural geology stereonets,
#' EBSD IPF triangles, RF Smith charts, atmospheric Skew-T Log-P diagrams,
#' Poincare hyperbolic disks, quaternary tetrahedra, reaction energy diagrams,
#' NMR, IR, MS mirror, cyclic voltammetry, EIS Nyquist/Bode, Arrhenius kinetics,
#' binary phase tie-lines, and 2D skeletal chemical structures.
#'
#' @param fig A `plotato_figure` object.
#' @param ax 1-based subplot index (default `1L`).
#' @param scale Ternary sum scale (`1.0` or `100.0`).
#' @param nticks Number of ternary grid ticks (`5L` default).
#' @param tlabel,llabel,rlabel Optional top, left, and right vertex labels.
#'
#' @return The modified `plotato_figure`, invisibly.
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

#' @rdname plt_ternary
#' @param t,l,r Barycentric top, left, and right coordinate vectors.
#' @param color Optional stroke/marker color string.
#' @param size Marker area in `pt^2` (`0` for default).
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

#' @rdname plt_ternary
#' @param kind Projection kind (`"schmidt"` equal-area or `"wulff"` equal-angle).
#' @param grid_spacing_deg Stereonet grid spacing in degrees (default `10`).
#' @param show_cardinals Logical; show N/E/S/W cardinal labels.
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

#' @rdname plt_ternary
#' @param strikes_deg,dips_deg Plane strikes and dips in degrees.
#' @param linewidth Line width in points (`0` for default).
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

#' @rdname plt_ternary
#' @param trends_deg,plunges_deg Linear pole trends and plunges in degrees.
#' @param marker_size Marker area in `pt^2` (`0` for default).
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

#' @rdname plt_ternary
#' @param trend_deg,plunge_deg Small-circle center trend and plunge in degrees.
#' @param half_angle_deg Small-circle cone half-angle in degrees.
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

#' @rdname plt_ternary
#' @param dirs Numeric `n x 3` matrix of crystal directions `[x, y, z]`.
#' @param show_grid Logical; draw IPF grid lines.
#' @param color_by_ipf Logical; color points by cubic IPF RGB key.
#' @param labels Optional character vector of point labels.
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

#' @rdname plt_ternary
#' @param show_admittance Logical; overlay constant-conductance/susceptance circles.
#' @param show_vswr Logical; overlay VSWR reference circles.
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

#' @rdname plt_ternary
#' @param z_real,z_imag Real and imaginary impedance vectors (ohms).
#' @param z0 Reference impedance in ohms (default `50`).
#' @param label Optional legend label.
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

#' @rdname plt_ternary
#' @param p_top,p_bottom Top and bottom pressure limits in hPa (`NaN` for defaults).
#' @param tmin,tmax Temperature bounds in degrees C (`NaN` for defaults).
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

#' @rdname plt_ternary
#' @param pressure_hpa Pressure profile in hPa.
#' @param temp_c Temperature profile in degrees C.
#' @param dewpoint_c Optional dewpoint profile in degrees C.
#' @param show_parcel Logical; draw lifted parcel profile.
#' @param shade_cape_cin Logical; shade CAPE and CIN regions.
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

#' @rdname plt_ternary
#' @param show_rings Logical; draw concentric hyperbolic distance rings.
#' @param tiling_p,tiling_q Optional `{p, q}` hyperbolic tessellation parameters (`0L` omits).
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

#' @rdname plt_ternary
#' @param edges Numeric `n_edges x 4` matrix `[x0, y0, x1, y1]` inside the unit disk.
#' @param alpha Opacity in `(0, 1]`.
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

#' @rdname plt_ternary
#' @param x,y Coordinates inside the Poincare unit disk (or molecule anchor coordinates).
#' @param scale_by_conformal Logical; scale marker areas by the conformal factor.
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

#' @rdname plt_ternary
#' @param azim_deg,elev_deg 3D camera azimuth and elevation angles in degrees.
#' @param label_a,label_b,label_c,label_d Tetrahedron vertex labels.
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

#' @rdname plt_ternary
#' @param a,b,c,d Quaternary composition vectors.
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

#' @rdname plt_ternary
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

#' @rdname plt_ternary
#' @param spec_json Character scalar JSON specification for the energy diagram.
plt_energy_diagram <- function(fig, spec_json, ax = 1L) {
  .Call(C_plotato_add_energy_diagram, assert_figure(fig), resolve_ax(ax), as.character(spec_json))
  invisible(fig)
}

#' @rdname plt_ternary
#' @param ppm Chemical shift vector in ppm.
#' @param intensity Spectral intensity vector.
#' @param invert_x Logical; invert chemical shift x-axis (IUPAC convention).
#' @param auto_pick_peaks Logical; annotate prominent NMR peaks.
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

#' @rdname plt_ternary
#' @param wavenumber_cm1 Wavenumber vector in `cm^-1`.
#' @param response Transmittance or absorbance vector.
#' @param transmittance Logical; `TRUE` for transmittance, `FALSE` for absorbance.
#' @param show_bands Logical; overlay diagnostic functional-group bands.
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

#' @rdname plt_ternary
#' @param query_mz,query_int Query spectrum m/z and intensity vectors.
#' @param ref_mz,ref_int Reference spectrum m/z and intensity vectors.
#' @param mz_tolerance Peak matching m/z tolerance (`0` for default).
#' @param show_cosine_badge Logical; show cosine similarity badge.
#' @param show_peak_labels Logical; label major matched peaks.
#' @param query_label,ref_label Optional legend labels for query and reference spectra.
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

#' @rdname plt_ternary
#' @param potential Electrode potential vector (V).
#' @param current Measured current vector.
#' @param iupac Logical; use IUPAC plotting convention.
#' @param detect_peaks Logical; annotate anodic/cathodic peaks.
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

#' @rdname plt_ternary
#' @param fit_randles Logical; overlay a Randles equivalent-circuit semicircle fit.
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

#' @rdname plt_ternary
#' @param frequencies Excitation frequency vector (Hz).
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

#' @rdname plt_ternary
#' @param negate_phase Logical; plot `-phase` on the y-axis.
#' @param show_45deg_line Logical; draw a 45-degree reference line.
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

#' @rdname plt_ternary
#' @param temperatures_k Absolute temperature vector in Kelvin.
#' @param rate_constants Reaction rate constants.
#' @param log10_mode Logical; use `log10(k)` instead of `ln(k)`.
#' @param show_confidence_band Logical; draw regression confidence band.
#' @param show_celsius_top Logical; add secondary Celsius top axis.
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

#' @rdname plt_ternary
#' @param x_alpha,x_beta Phase boundary mole fractions.
#' @param temperature Tie-line temperature.
#' @param x0 Overall alloy/mixture composition between `x_alpha` and `x_beta`.
#' @param alpha_name,beta_name Optional phase labels.
#' @param show_brackets Logical; show lever-rule fraction brackets.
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

#' @rdname plt_ternary
#' @param name Built-in molecule preset name (`"water"`, `"benzene"`, `"caffeine"`, `"aspirin"`).
#' @param width,height Optional inset width and height (`0` for full-axes layout).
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
