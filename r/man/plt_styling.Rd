\name{plt_theme}
\alias{plt_theme}
\alias{plt_suptitle}
\alias{plt_spacing}
\alias{plt_journal_preset}
\alias{plt_register_font}
\alias{plt_register_font_dir}
\title{Figure Themes, Super-Titles, Spacing, Journal Presets, and Fonts}
\description{
Configure figure-level appearance, publication journal layout presets, and
runtime TrueType/OpenType font registration across all Plotato backends.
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
\item{theme}{Theme name such as \code{"light"}, \code{"dark"}, \code{"publication"},
\code{"nature"}, \code{"ultraplot"}, \code{"paper"}, or \code{"presentation"}.}
\item{suptitle}{Optional figure-level super-title string (\code{NULL} or \code{""} clears).}
\item{wspace}{Horizontal spacing between subplot columns in points (\code{NaN} leaves unchanged).}
\item{hspace}{Vertical spacing between subplot rows in points (\code{NaN} leaves unchanged).}
\item{name}{Journal preset name (\code{"nature"}, \code{"science"}, \code{"pnas"},
\code{"ieee"}, \code{"aps"}, \code{"cell"}, \code{"lancet"}, or \code{"nejm"}).}
\item{columns}{Column width multiplier (for example \code{1}, \code{1.5}, or \code{2}).}
\item{aspect}{Optional aspect ratio (\code{NaN} or \code{0} uses preset default).}
\item{path}{Path to a \code{.ttf}, \code{.otf}, or \code{.ttc} font file.}
\item{dir}{Path to a directory scanned recursively for font files.}
}
\value{
Figure modifiers return \code{fig} invisibly for piping. \code{plt_register_font()}
and \code{plt_register_font_dir()} return the integer count of newly registered fonts.
}
\examples{
\dontrun{
fig <- plotato_figure() |>
  plt_theme("publication") |>
  plt_journal_preset("nature", columns = 1) |>
  plt_suptitle("Experimental Summary")
}
}
