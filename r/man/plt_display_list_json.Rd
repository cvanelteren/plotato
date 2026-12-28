\name{plt_display_list_json}
\alias{plt_display_list_json}
\title{Custom DisplayList JSON Layers}
\description{
Attach a serialized \code{DisplayList} JSON payload to any subplot of a
\code{plotato_figure} so custom vector and raster recipes render identically
across SVG, PDF, Typst, CPU/WGPU raster, and HTML backends.
}
\usage{
plt_display_list_json(
  fig,
  display_list_json,
  ax = 1L,
  label = NULL,
  legend_color = NULL,
  zorder = NULL
)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{display_list_json}{Length-1 character string containing a UTF-8 JSON
  \code{DisplayList} payload (e.g. \code{'{"commands":[...]}'}).}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{label}{Optional legend entry label string.}
\item{legend_color}{Optional hex or CSS legend swatch color string.}
\item{zorder}{Optional numeric or integer drawing z-order (\code{NULL} uses automatic insertion order).}
}
\value{
Returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
dl_json <- paste0(
  '{"commands":[{"Rect":{"rect":{"x":1.0,"y":1.0,"width":3.0,"height":2.0},',
  '"fill":{"color":{"r":0.15,"g":0.39,"b":0.92,"a":1.0},"alpha":0.85},',
  '"stroke":{"color":{"r":0.1,"g":0.1,"b":0.1,"a":1.0},"width_pt":1.0}}}]}'
)
fig <- plotato_figure(width = 5.5, height = 3.6, dpi = 120) |>
  plt_plot(c(0, 5), c(0, 4), label = "Baseline", color = "#1b6ca8") |>
  plt_display_list_json(dl_json, ax = 1L, label = "Custom Recipe",
    legend_color = "#2563eb", zorder = 5L) |>
  plt_format(title = "Custom DisplayList Recipe", xlabel = "X", ylabel = "Y") |>
  plt_legend(loc = "upper right")
svg <- plt_to_svg(fig)
}
}
