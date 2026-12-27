\name{plt_styling}
\alias{plt_theme}
\alias{plt_suptitle}
\alias{plt_spacing}
\alias{plt_journal_preset}
\alias{plt_register_font}
\alias{plt_register_font_dir}
\title{Themes, Super-Titles, Spacing, Journal Presets, and Custom Fonts}
\description{
Configure figure-wide visual themes, centered super-titles, subplot gutters, curated publication journal layout presets, and runtime TrueType/OpenType font registration across all Plotato backends.
}
\usage{
plt_theme(fig, theme)

plt_suptitle(fig, suptitle = NULL)

plt_spacing(fig, wspace = NaN, hspace = NaN)

plt_journal_preset(fig, name, columns = 1.0, aspect = NaN)

plt_register_font(path)

plt_register_font_dir(dir)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{theme}{Theme name (for example \code{"light"}, \code{"dark"}, \code{"publication"}, \code{"nature"}, \code{"ultraplot"}, \code{"paper"}, or \code{"presentation"}).}
\item{suptitle}{Character scalar title, or \code{NULL} / \code{""} to clear.}
\item{wspace}{Horizontal spacing between subplot columns in points (\code{NaN} leaves unchanged).}
\item{hspace}{Vertical spacing between subplot rows in points (\code{NaN} leaves unchanged).}
\item{name}{Journal preset name (\code{"nature"}, \code{"science"}, \code{"pnas"}, \code{"ieee"}, \code{"aps"}, \code{"cell"}, \code{"lancet"}, \code{"nejm"}).}
\item{columns}{Column width multiplier (for example \code{1}, \code{1.5}, or \code{2}).}
\item{aspect}{Optional aspect ratio (\code{0} or \code{NaN} for preset default).}
\item{path}{Path to a \code{.ttf}, \code{.otf}, or \code{.ttc} font file.}
\item{dir}{Path to a directory scanned recursively for font files.}
}
\value{
\code{plt_theme()}, \code{plt_suptitle()}, \code{plt_spacing()}, and \code{plt_journal_preset()} return the modified \code{plotato_figure} invisibly. \code{plt_register_font()} and \code{plt_register_font_dir()} return the integer count of newly registered fonts.
}
\examples{
\dontrun{
depth_m <- seq(0, 500, length.out = 90)
temp_c <- 18.0 * exp(-depth_m / 180.0) + 4.0
sal_psu <- 34.2 + 0.8 * (1.0 - exp(-depth_m / 140.0))
fig <- plotato_figure(1L, 2L) |>
  plt_journal_preset("nature", columns = 2.0, aspect = 0.48) |>
  plt_theme("publication") |>
  plt_plot(temp_c, depth_m, ax = 1L, color = "#d95f02", label = "Temperature") |>
  plt_plot(sal_psu, depth_m, ax = 2L, color = "#1b9e77", label = "Salinity") |>
  plt_format(ax = 1L, xlabel = "Temperature (deg C)", ylabel = "Depth (m)") |>
  plt_format(ax = 2L, xlabel = "Salinity (PSU)", ylabel = "Depth (m)") |>
  plt_spacing(wspace = 20, hspace = 16) |>
  plt_suptitle("North Atlantic CTD Hydrographic Cast")
}
}
