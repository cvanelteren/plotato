\name{plt_ternary}
\alias{plt_ternary}
\alias{plt_ternary_scatter}
\alias{plt_stereonet_grid}
\alias{plt_stereonet_planes}
\alias{plt_stereonet_poles}
\alias{plt_stereonet_small_circle}
\alias{plt_ipf_triangle}
\alias{plt_smith_grid}
\alias{plt_smith_impedance}
\alias{plt_skewt_grid}
\alias{plt_skewt_sounding}
\alias{plt_poincare_grid}
\alias{plt_poincare_geodesics}
\alias{plt_poincare_nodes}
\alias{plt_quaternary_frame}
\alias{plt_quaternary_scatter}
\alias{plt_quaternary_line}
\alias{plt_energy_diagram}
\alias{plt_nmr_spectrum}
\alias{plt_ir_spectrum}
\alias{plt_ms_mirror}
\alias{plt_cyclic_voltammetry}
\alias{plt_nyquist}
\alias{plt_bode_magnitude}
\alias{plt_bode_phase}
\alias{plt_arrhenius}
\alias{plt_tie_line}
\alias{plt_molecule2d}
\title{Scientific Coordinate Systems, Projections, Chemistry, and Spectroscopy}
\description{
Pipe-friendly wrappers for ternary simplexes, structural geology stereonets,
EBSD IPF triangles, RF Smith charts, atmospheric Skew-T Log-P soundings,
Poincare hyperbolic disks, quaternary tetrahedra, reaction energy diagrams,
NMR, IR, MS mirror, cyclic voltammetry, EIS Nyquist/Bode, Arrhenius kinetics,
binary phase tie-lines, and 2D skeletal chemical structures.
}
\usage{
plt_ternary(
  fig,
  ax = 1L,
  scale = 1.0,
  nticks = 5L,
  tlabel = NULL,
  llabel = NULL,
  rlabel = NULL
)

plt_ternary_scatter(fig, t, l, r, ax = 1L, color = NULL, size = 0.0)

plt_stereonet_grid(
  fig,
  ax = 1L,
  kind = "schmidt",
  grid_spacing_deg = 10.0,
  show_cardinals = TRUE
)

plt_stereonet_planes(
  fig,
  strikes_deg,
  dips_deg,
  ax = 1L,
  kind = "schmidt",
  color = NULL,
  linewidth = 0.0
)

plt_stereonet_poles(
  fig,
  trends_deg,
  plunges_deg,
  ax = 1L,
  kind = "schmidt",
  color = NULL,
  marker_size = 0.0
)

plt_stereonet_small_circle(
  fig,
  trend_deg,
  plunge_deg,
  half_angle_deg,
  ax = 1L,
  kind = "schmidt",
  color = NULL,
  linewidth = 0.0
)

plt_ipf_triangle(
  fig,
  dirs,
  ax = 1L,
  kind = "equal_area",
  show_grid = TRUE,
  color_by_ipf = TRUE,
  color = NULL,
  marker_size = 0.0,
  labels = NULL
)

plt_smith_grid(
  fig,
  ax = 1L,
  show_admittance = FALSE,
  show_vswr = FALSE
)

plt_smith_impedance(
  fig,
  z_real,
  z_imag,
  ax = 1L,
  z0 = 50.0,
  color = NULL,
  linewidth = 0.0,
  label = NULL
)

plt_skewt_grid(
  fig,
  ax = 1L,
  p_top = NaN,
  p_bottom = NaN,
  tmin = NaN,
  tmax = NaN
)

plt_skewt_sounding(
  fig,
  pressure_hpa,
  temp_c,
  dewpoint_c = NULL,
  ax = 1L,
  show_parcel = TRUE,
  shade_cape_cin = TRUE
)

plt_poincare_grid(
  fig,
  ax = 1L,
  show_rings = TRUE,
  tiling_p = 0L,
  tiling_q = 0L
)

plt_poincare_geodesics(
  fig,
  edges,
  ax = 1L,
  color = NULL,
  linewidth = 0.0,
  alpha = 0.0,
  label = NULL
)

plt_poincare_nodes(
  fig,
  x,
  y,
  ax = 1L,
  labels = NULL,
  color = NULL,
  marker_size = 0.0,
  scale_by_conformal = TRUE,
  label = NULL
)

plt_quaternary_frame(
  fig,
  ax = 1L,
  azim_deg = 35.0,
  elev_deg = 22.0,
  label_a = "A",
  label_b = "B",
  label_c = "C",
  label_d = "D"
)

plt_quaternary_scatter(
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
)

plt_quaternary_line(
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
)

plt_energy_diagram(fig, spec_json, ax = 1L)

plt_nmr_spectrum(
  fig,
  ppm,
  intensity,
  ax = 1L,
  invert_x = TRUE,
  auto_pick_peaks = TRUE,
  color = NULL,
  linewidth = 0.0,
  label = NULL
)

plt_ir_spectrum(
  fig,
  wavenumber_cm1,
  response,
  ax = 1L,
  transmittance = TRUE,
  show_bands = TRUE,
  color = NULL,
  linewidth = 0.0,
  label = NULL
)

plt_ms_mirror(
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
)

plt_cyclic_voltammetry(
  fig,
  potential,
  current,
  ax = 1L,
  iupac = TRUE,
  detect_peaks = TRUE,
  color = NULL,
  linewidth = 0.0,
  label = NULL
)

plt_nyquist(
  fig,
  z_real,
  z_imag,
  ax = 1L,
  fit_randles = TRUE,
  color = NULL,
  marker_size = 0.0,
  label = NULL
)

plt_bode_magnitude(
  fig,
  frequencies,
  z_real,
  z_imag,
  ax = 1L,
  color = NULL,
  linewidth = 0.0,
  label = NULL
)

plt_bode_phase(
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
)

plt_arrhenius(
  fig,
  temperatures_k,
  rate_constants,
  ax = 1L,
  log10_mode = FALSE,
  show_confidence_band = TRUE,
  show_celsius_top = TRUE,
  color = NULL,
  label = NULL
)

plt_tie_line(
  fig,
  x_alpha,
  x_beta,
  temperature,
  x0,
  ax = 1L,
  alpha_name = NULL,
  beta_name = NULL,
  show_brackets = TRUE
)

plt_molecule2d(
  fig,
  name,
  ax = 1L,
  x = 0.0,
  y = 0.0,
  width = 0.0,
  height = 0.0
)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{ax}{1-based integer subplot index (default \code{1L}).}
\item{scale}{Ternary simplex sum scale (default \code{1.0}).}
\item{nticks}{Number of ternary grid ticks.}
\item{tlabel, llabel, rlabel}{Optional ternary vertex labels.}
\item{t, l, r}{Barycentric ternary coordinate vectors.}
\item{color}{Optional color string.}
\item{size}{Marker area in \code{pt^2}.}
\item{kind}{Projection kind (\code{"schmidt"}, \code{"wulff"}, \code{"equal_area"}).}
\item{grid_spacing_deg}{Stereonet grid spacing in degrees.}
\item{show_cardinals}{Logical; display N/E/S/W cardinal labels.}
\item{strikes_deg, dips_deg}{Plane strike and dip vectors in degrees.}
\item{linewidth}{Line width in points (\code{0} for default).}
\item{trends_deg, plunges_deg}{Linear pole trend and plunge vectors in degrees.}
\item{marker_size}{Marker area in \code{pt^2} (\code{0} for default).}
\item{trend_deg, plunge_deg, half_angle_deg}{Small-circle center and half-angle in degrees.}
\item{dirs}{Numeric \code{n x 3} matrix of crystal directions.}
\item{show_grid}{Logical; draw IPF grid lines.}
\item{color_by_ipf}{Logical; color points by cubic IPF RGB key.}
\item{labels}{Optional character vector of point labels.}
\item{show_admittance, show_vswr}{Logical toggles for Smith chart overlays.}
\item{z_real, z_imag}{Real and imaginary impedance vectors.}
\item{z0}{Reference impedance in ohms (default \code{50}).}
\item{label}{Optional legend label.}
\item{p_top, p_bottom, tmin, tmax}{Skew-T pressure (hPa) and temperature (C) bounds.}
\item{pressure_hpa, temp_c, dewpoint_c}{Atmospheric sounding profiles.}
\item{show_parcel, shade_cape_cin}{Logical toggles for parcel trace and CAPE/CIN shading.}
\item{show_rings, tiling_p, tiling_q}{Poincare disk grid and tessellation options.}
\item{edges}{Numeric \code{n_edges x 4} matrix of Poincare geodesic endpoints.}
\item{alpha}{Opacity in \code{(0, 1]}.}
\item{x, y}{Poincare disk node coordinates or molecule inset anchor coordinates.}
\item{scale_by_conformal}{Logical; scale Poincare markers by conformal factor.}
\item{azim_deg, elev_deg}{3D camera azimuth and elevation angles in degrees.}
\item{label_a, label_b, label_c, label_d}{Quaternary tetrahedron vertex labels.}
\item{a, b, c, d}{Quaternary composition vectors.}
\item{spec_json}{Character scalar JSON specification.}
\item{ppm, intensity}{NMR chemical shift (ppm) and intensity vectors.}
\item{invert_x, auto_pick_peaks}{Logical NMR axis inversion and peak-picking toggles.}
\item{wavenumber_cm1, response}{IR wavenumber and transmittance/absorbance vectors.}
\item{transmittance, show_bands}{Logical IR display toggles.}
\item{query_mz, query_int, ref_mz, ref_int}{Query and reference MS m/z and intensity vectors.}
\item{mz_tolerance, show_cosine_badge, show_peak_labels, query_label, ref_label}{MS mirror matching and annotation options.}
\item{potential, current, iupac, detect_peaks}{Cyclic voltammetry data and convention options.}
\item{fit_randles}{Logical; overlay Randles semicircle fit on Nyquist plot.}
\item{frequencies}{Excitation frequencies in Hz.}
\item{negate_phase, show_45deg_line}{Bode phase plotting options.}
\item{temperatures_k, rate_constants, log10_mode, show_confidence_band, show_celsius_top}{Arrhenius kinetics data and display options.}
\item{x_alpha, x_beta, temperature, x0, alpha_name, beta_name, show_brackets}{Binary tie-line and lever-rule options.}
\item{name, width, height}{Built-in 2D molecule preset name (\code{"water"}, \code{"benzene"}, \code{"caffeine"}, \code{"aspirin"}) and optional inset size.}
}
\value{
The modified \code{plotato_figure} object, invisibly.
}
\examples{
\dontrun{
fig <- plotato_figure() |>
  plt_smith_grid(show_vswr = TRUE) |>
  plt_smith_impedance(c(25, 50, 75), c(-20, 0, 30))
}
}
