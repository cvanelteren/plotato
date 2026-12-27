\name{plotato_figure}
\alias{plotato_figure}
\alias{plotato_from_json}
\alias{plt_to_json}
\alias{plt_apply_patch}
\alias{format.plotato_figure}
\alias{print.plotato_figure}
\alias{as.character.plotato_figure}
\title{Create, Inspect, Patch, and Serialize Plotato Figures}
\description{
Allocate a new multi-panel \code{plotato_figure}, round-trip a figure specification through JSON, apply an atomic RFC 6902 JSON Patch, or inspect and serialize figures with S3 methods.
}
\usage{
plotato_figure(nrows = 1L, ncols = 1L, width = NULL, height = NULL, dpi = 150)

plotato_from_json(json)

plt_to_json(fig)

plt_apply_patch(fig, patch_json)

\method{format}{plotato_figure}(x, ...)

\method{print}{plotato_figure}(x, ...)

\method{as.character}{plotato_figure}(x, ...)
}
\arguments{
\item{nrows}{Positive integer number of subplot rows (default \code{1L}).}
\item{ncols}{Positive integer number of subplot columns (default \code{1L}).}
\item{width}{Optional figure width in inches (\code{0} or \code{NULL} for automatic sizing).}
\item{height}{Optional figure height in inches (\code{0} or \code{NULL} for automatic sizing).}
\item{dpi}{Dots per inch for raster exports (default \code{150}).}
\item{json}{Character scalar containing a serialized Plotato \code{FigureSpec} JSON string.}
\item{fig}{A \code{plotato_figure} object.}
\item{patch_json}{Character scalar containing an RFC 6902 JSON Patch array.}
\item{x}{A \code{plotato_figure} object.}
\item{...}{Unused additional arguments.}
}
\value{
\code{plotato_figure()} and \code{plotato_from_json()} return a \code{plotato_figure} S3 object. \code{plt_to_json()}, \code{format()}, and \code{as.character()} return UTF-8 character scalars. \code{plt_apply_patch()} and \code{print()} return the figure invisibly.
}
\examples{
\dontrun{
t_sec <- seq(0, 12, length.out = 120)
voltage <- exp(-0.22 * t_sec) * sin(2.4 * t_sec)
fig <- plotato_figure(1L, 2L, width = 7.4, height = 3.2, dpi = 200) |>
  plt_plot(t_sec, voltage, ax = 1L, color = "#1b6ca8", label = "Transient") |>
  plt_format(ax = 1L, title = "RLC Response", xlabel = "Time (s)",
    ylabel = "mV") |>
  plt_hist(voltage, ax = 2L, bins = 20L, density = TRUE, color = "#2b5b84") |>
  plt_format(ax = 2L, title = "Amplitude Density", xlabel = "mV",
    ylabel = "Density")
print(fig)
patch <- '[{"op":"replace","path":"/axes/0/title","value":"Verified RLC Response"}]'
fig <- plt_apply_patch(fig, patch)
spec_json <- plt_to_json(fig)
restored <- plotato_from_json(spec_json)
}
}
