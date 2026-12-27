\name{plt_chem_electrochem}
\alias{plt_cyclic_voltammetry}
\alias{plt_nyquist}
\alias{plt_bode_magnitude}
\alias{plt_bode_phase}
\alias{plt_arrhenius}
\title{Electrochemistry and Kinetics (Cyclic Voltammetry, EIS Nyquist/Bode, Arrhenius)}
\description{
Analyze electrochemical redox couples and reaction kinetics using IUPAC/US cyclic voltammograms, EIS Nyquist semicircle fits, Bode magnitude and phase curves, and Arrhenius activation-energy linear regressions.
}
\usage{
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
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{potential}{Electrode potential vector (V).}
\item{current}{Measured Faradaic current vector matching \code{length(potential)}.}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{iupac}{Logical; use IUPAC plotting convention.}
\item{detect_peaks}{Logical; annotate anodic and cathodic redox peaks.}
\item{color}{Optional curve color string.}
\item{linewidth}{Line width in points (\code{0} for default).}
\item{label}{Optional legend label.}
\item{z_real}{Real impedance component \code{Z'} in ohms.}
\item{z_imag}{Imaginary impedance component \code{Z''} in ohms.}
\item{fit_randles}{Logical; overlay a Randles equivalent-circuit semicircle fit.}
\item{marker_size}{Marker size in points (\code{0} for default).}
\item{frequencies}{Excitation frequency vector in Hz.}
\item{negate_phase}{Logical; plot \code{-phase} positive upward on the y-axis.}
\item{show_45deg_line}{Logical; draw a 45-degree reference line.}
\item{temperatures_k}{Absolute temperature vector in Kelvin.}
\item{rate_constants}{Positive reaction rate constants matching \code{length(temperatures_k)}.}
\item{log10_mode}{Logical; use \code{log10(k)} instead of natural log \code{ln(k)}.}
\item{show_confidence_band}{Logical; draw 95\% regression confidence band.}
\item{show_celsius_top}{Logical; add secondary Celsius top axis.}
}
\value{
Each electrochemistry/kinetics builder returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
freqs <- 10^seq(-1, 5, length.out = 50)
w <- 2 * pi * freqs
z <- 12 + 85 / (1 + 1i * w * 85 * 2.5e-5)
temps <- c(298, 313, 328, 343, 358, 373)
rates <- 2.5e9 * exp(-62000 / (8.314 * temps))
fig <- plotato_figure(1L, 3L, width = 10.6, height = 3.6) |>
  plt_nyquist(Re(z), Im(z), ax = 1L, fit_randles = TRUE, color = "#1b6ca8",
    label = "Cell A") |>
  plt_format(ax = 1L, title = "EIS Nyquist", xlabel = "Z' (Ohm)",
    ylabel = "-Z'' (Ohm)") |>
  plt_bode_magnitude(freqs, Re(z), Im(z), ax = 2L, color = "#d95f02") |>
  plt_format(ax = 2L, title = "EIS Bode Magnitude", xlabel = "Frequency (Hz)",
    ylabel = "|Z| (Ohm)") |>
  plt_arrhenius(temps, rates, ax = 3L, show_confidence_band = TRUE,
    show_celsius_top = TRUE) |>
  plt_format(ax = 3L, title = "Arrhenius Kinetics", xlabel = "1000 / T (K^-1)",
    ylabel = "ln(k)")
}
}
