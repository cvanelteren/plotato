\name{plt_render}
\alias{plt_to_svg}
\alias{plt_to_pdf}
\alias{plt_to_png}
\alias{plt_to_tiff}
\alias{plt_to_html}
\alias{plt_to_cvd_png}
\alias{plt_save}
\title{Render and Save Figures to SVG, PDF, PNG, TIFF, HTML, and CVD PNG}
\description{
Render a \code{plotato_figure} in memory to publication vector SVG or PDF, GPU/CPU raster PNG or lossless TIFF, interactive HTML5 (standalone or embeddable), or color-vision-deficiency simulated PNG, or write directly to disk with automatic extension dispatch.
}
\usage{
plt_to_svg(fig)

plt_to_pdf(fig)

plt_to_png(fig, dpi = NULL, cpu = FALSE)

plt_to_tiff(fig, dpi = NULL, compression = "lzw", alpha = FALSE, cpu = FALSE)

plt_to_html(fig, embed = FALSE)

plt_to_cvd_png(
  fig,
  cvd = c("deuteranopia", "protanopia", "tritanopia", "achromatopsia"),
  severity = 1.0,
  dpi = NULL
)

plt_save(fig, path, dpi = NULL, cpu = FALSE, compression = "lzw", alpha = FALSE)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{dpi}{Optional rasterization DPI (\code{NULL} uses the figure's configured DPI).}
\item{cpu}{Logical; force the pure-Rust CPU rasterizer when \code{TRUE}.}
\item{compression}{Lossless TIFF compression: \code{"lzw"}, \code{"deflate"}, or \code{"none"}.}
\item{alpha}{Logical; include alpha channel (RGBA8) when \code{TRUE}, or emit 3-channel RGB8 when \code{FALSE}.}
\item{embed}{Logical; return an embeddable HTML fragment when \code{TRUE} instead of a standalone HTML5 document.}
\item{cvd}{Color vision deficiency type: \code{"deuteranopia"}, \code{"protanopia"}, \code{"tritanopia"}, or \code{"achromatopsia"}.}
\item{severity}{Numeric severity in \code{[0, 1]} (default \code{1.0}).}
\item{path}{Output file path whose extension selects the export format.}
}
\value{
\code{plt_to_svg()} and \code{plt_to_html()} return UTF-8 character scalars. \code{plt_to_pdf()}, \code{plt_to_png()}, \code{plt_to_tiff()}, and \code{plt_to_cvd_png()} return raw byte vectors. \code{plt_save()} returns \code{path} invisibly.
}
\examples{
\dontrun{
freq_mhz <- seq(1, 100, length.out = 120)
lorentz <- 1.0 / (1.0 + ((freq_mhz - 42.0) / 9.5)^2)
gauss <- exp(-0.5 * ((freq_mhz - 62.0) / 7.0)^2)
fig <- plotato_figure(width = 5.6, height = 3.5, dpi = 300) |>
  plt_plot(freq_mhz, lorentz, color = "#0072B2", label = "Lorentzian") |>
  plt_plot(freq_mhz, gauss, color = "#D55E00", linestyle = "--",
    label = "Gaussian") |>
  plt_format(title = "Spectroscopic Line Profiles", xlabel = "Frequency (MHz)",
    ylabel = "AU") |>
  plt_legend(loc = "upper right")
svg_str <- plt_to_svg(fig)
pdf_raw <- plt_to_pdf(fig)
png_raw <- plt_to_png(fig, dpi = 300, cpu = TRUE)
tiff_raw <- plt_to_tiff(fig, dpi = 300, compression = "lzw", alpha = FALSE,
  cpu = TRUE)
cvd_raw <- plt_to_cvd_png(fig, cvd = "deuteranopia", dpi = 150)
plt_save(fig, tempfile(fileext = ".svg"))
}
}
