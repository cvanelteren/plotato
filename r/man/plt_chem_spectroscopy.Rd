\name{plt_chem_spectroscopy}
\alias{plt_nmr_spectrum}
\alias{plt_ir_spectrum}
\alias{plt_ms_mirror}
\alias{plt_energy_diagram}
\alias{plt_tie_line}
\alias{plt_molecule2d}
\title{Spectroscopy, Reaction Energetics, Phase Tie-Lines, and 2D Molecules}
\description{
Plot 1D NMR spectra, FTIR transmittance/absorbance spectra, head-to-tail MS/MS mirror comparisons, reaction coordinate energy diagrams, binary phase lever-rule tie-lines, and built-in 2D skeletal chemical structures.
}
\usage{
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

plt_energy_diagram(fig, spec_json, ax = 1L)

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

plt_molecule2d(fig, name, ax = 1L, x = 0.0, y = 0.0, width = 0.0, height = 0.0)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{ppm}{Chemical shift vector in parts per million (ppm).}
\item{intensity}{Spectral signal intensity vector matching \code{length(ppm)}.}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{invert_x}{Logical; invert chemical shift x-axis per IUPAC convention.}
\item{auto_pick_peaks}{Logical; annotate prominent NMR peaks.}
\item{color}{Optional trace color string.}
\item{linewidth}{Line width in points (\code{0} for default).}
\item{label}{Optional legend label.}
\item{wavenumber_cm1}{Wavenumber vector in \code{cm^-1}.}
\item{response}{Transmittance (\%) or absorbance vector matching \code{length(wavenumber_cm1)}.}
\item{transmittance}{Logical; \code{TRUE} for transmittance, \code{FALSE} for absorbance.}
\item{show_bands}{Logical; overlay diagnostic functional-group bands.}
\item{query_mz}{Numeric vector of query fragment m/z values.}
\item{query_int}{Numeric vector of query fragment intensities.}
\item{ref_mz}{Numeric vector of reference fragment m/z values.}
\item{ref_int}{Numeric vector of reference fragment intensities.}
\item{mz_tolerance}{Peak matching m/z tolerance (\code{0} for default).}
\item{show_cosine_badge}{Logical; show spectral cosine similarity badge.}
\item{show_peak_labels}{Logical; label major matched fragment peaks.}
\item{query_label}{Optional label for the top query spectrum.}
\item{ref_label}{Optional label for the bottom reference spectrum.}
\item{spec_json}{Character scalar JSON specification defining \code{states} or \code{pathways} and energy units.}
\item{x_alpha}{Left phase boundary composition.}
\item{x_beta}{Right phase boundary composition.}
\item{temperature}{Isotherm temperature coordinate.}
\item{x0}{Overall alloy/mixture composition between \code{x_alpha} and \code{x_beta}.}
\item{alpha_name}{Optional label for the left phase boundary.}
\item{beta_name}{Optional label for the right phase boundary.}
\item{show_brackets}{Logical; show lever-rule phase fraction brackets.}
\item{name}{Built-in molecule preset name (\code{"water"}, \code{"benzene"}, \code{"caffeine"}, \code{"aspirin"}).}
\item{x}{Inset lower-left x anchor (\code{0} for full-axes layout).}
\item{y}{Inset lower-left y anchor (\code{0} for full-axes layout).}
\item{width}{Optional inset width (\code{0} for full-axes layout).}
\item{height}{Optional inset height (\code{0} for full-axes layout).}
}
\value{
Each chemistry/spectroscopy builder returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
ppm <- seq(0.5, 5.0, length.out = 360)
lor <- function(x, x0, g, h) h / (1 + ((x - x0) / g)^2)
nmr <- lor(ppm, 1.24, 0.03, 1.0) + lor(ppm, 3.68, 0.035, 0.72) +
  lor(ppm, 2.61, 0.04, 0.45)
qmz <- c(110.07, 138.06, 152.08, 195.09)
qint <- c(28, 64, 42, 100)
rmz <- c(110.07, 138.07, 152.08, 195.09)
rint <- c(30, 61, 39, 100)
fig <- plotato_figure(1L, 3L, width = 10.6, height = 3.5) |>
  plt_nmr_spectrum(ppm, nmr, ax = 1L, invert_x = TRUE, auto_pick_peaks = TRUE,
    color = "#1b6ca8") |>
  plt_format(ax = 1L, title = "1H NMR (400 MHz)", xlabel = "Chemical shift (ppm)",
    ylabel = "AU") |>
  plt_ms_mirror(qmz, qint, rmz, rint, ax = 2L, mz_tolerance = 0.02,
    query_label = "Sample", ref_label = "Library") |>
  plt_format(ax = 2L, title = "Caffeine MS/MS Match", xlabel = "m/z",
    ylabel = "Intensity (\%)") |>
  plt_molecule2d("caffeine", ax = 3L) |>
  plt_format(ax = 3L, title = "Caffeine Structure")
}
}
