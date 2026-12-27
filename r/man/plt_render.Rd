\name{plt_to_svg}
\alias{plt_to_svg}
\alias{plt_to_pdf}
\alias{plt_to_png}
\alias{plt_to_tiff}
\alias{plt_to_html}
\alias{plt_to_cvd_png}
\alias{plt_save}
\title{Render and Export Plotato Figures}
\description{
Render a \code{plotato_figure} in memory to vector SVG, vector PDF, raster PNG,
publication lossless TIFF, color-vision-deficiency simulated PNG, or interactive
HTML, or save directly to disk based on file extension.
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
\item{alpha}{Logical; emit RGBA8 TIFF when \code{TRUE}, or 3-channel RGB8 when \code{FALSE}.}
\item{embed}{Logical; return an embeddable HTML fragment when \code{TRUE}.}
\item{cvd}{Color vision deficiency type: \code{"deuteranopia"}, \code{"protanopia"},
\code{"tritanopia"}, or \code{"achromatopsia"}.}
\item{severity}{Numeric severity in \code{[0, 1]} (default \code{1.0}).}
\item{path}{Output file path with extension \code{.svg}, \code{.pdf}, \code{.png},
\code{.tif}, \code{.tiff}, \code{.html}, \code{.htm}, or \code{.json}.}
}
\value{
\code{plt_to_svg()} and \code{plt_to_html()} return UTF-8 character scalars.
\code{plt_to_pdf()}, \code{plt_to_png()}, \code{plt_to_tiff()}, and \code{plt_to_cvd_png()} return raw vectors.
\code{plt_save()} writes the file and returns \code{path} invisibly.
}
\examples{
\dontrun{
fig <- plotato_figure() |> plt_plot(1:10, (1:10)^2)
svg <- plt_to_svg(fig)
tmp <- tempfile(fileext = ".png")
plt_save(fig, tmp, cpu = TRUE)
}
}
