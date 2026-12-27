\name{plt_sci_rf_atmo}
\alias{plt_smith_grid}
\alias{plt_smith_impedance}
\alias{plt_skewt_grid}
\alias{plt_skewt_sounding}
\title{RF Microwave Smith Charts and Atmospheric Skew-T Log-P Soundings}
\description{
Configure 50-Ohm impedance Smith Charts with admittance and VSWR overlays, and plot vertical radiosonde atmospheric soundings on Skew-T Log-P thermodynamic diagrams with parcel ascent and CAPE/CIN shading.
}
\usage{
plt_smith_grid(fig, ax = 1L, show_admittance = FALSE, show_vswr = FALSE)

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

plt_skewt_grid(fig, ax = 1L, p_top = NaN, p_bottom = NaN, tmin = NaN, tmax = NaN)

plt_skewt_sounding(
  fig,
  pressure_hpa,
  temp_c,
  dewpoint_c = NULL,
  ax = 1L,
  show_parcel = TRUE,
  shade_cape_cin = TRUE
)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{show_admittance}{Logical; overlay constant-conductance and susceptance curves.}
\item{show_vswr}{Logical; overlay concentric constant-VSWR reference circles.}
\item{z_real}{Numeric vector of real resistance values in ohms.}
\item{z_imag}{Numeric vector of imaginary reactance values in ohms matching \code{length(z_real)}.}
\item{z0}{Reference characteristic impedance in ohms (default \code{50}).}
\item{color}{Optional trace color string.}
\item{linewidth}{Line width in points (\code{0} for default).}
\item{label}{Optional legend label.}
\item{p_top}{Upper atmospheric pressure limit in hPa (\code{NaN} for default \code{100}).}
\item{p_bottom}{Surface pressure limit in hPa (\code{NaN} for default \code{1050}).}
\item{tmin}{Left surface temperature bound in degrees C (\code{NaN} for default \code{-40}).}
\item{tmax}{Right surface temperature bound in degrees C (\code{NaN} for default \code{50}).}
\item{pressure_hpa}{Numeric vector of pressure levels in hPa.}
\item{temp_c}{Numeric vector of air temperatures in degrees C.}
\item{dewpoint_c}{Optional numeric vector of dewpoint temperatures in degrees C.}
\item{show_parcel}{Logical; draw lifted surface parcel profile.}
\item{shade_cape_cin}{Logical; shade CAPE and CIN buoyancy regions.}
}
\value{
Each RF/atmospheric builder returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
theta <- seq(-1.1, 1.3, length.out = 60)
r_ohm <- 48 + 12 * cos(theta)
x_ohm <- 45 * theta
p_hpa <- c(1005, 925, 850, 700, 500, 300, 200)
temp_c <- c(28, 22, 16.5, 5.2, -13.0, -42.0, -57.5)
dewp_c <- c(22.5, 17.5, 11.8, -1.5, -24.0, -54.0, -69.0)
fig <- plotato_figure(1L, 2L, width = 9.0, height = 4.4) |>
  plt_smith_grid(ax = 1L, show_admittance = TRUE, show_vswr = TRUE) |>
  plt_smith_impedance(r_ohm, x_ohm, ax = 1L, z0 = 50, color = "#1b6ca8",
    linewidth = 1.8) |>
  plt_format(ax = 1L, title = "RF Matching Network (50 Ohm)") |>
  plt_skewt_grid(ax = 2L, p_top = 150, p_bottom = 1020) |>
  plt_skewt_sounding(p_hpa, temp_c, dewpoint_c = dewp_c, ax = 2L,
    show_parcel = TRUE, shade_cape_cin = TRUE) |>
  plt_format(ax = 2L, title = "Convective Radiosonde Sounding")
}
}
