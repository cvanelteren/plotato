\name{plotato_figure}
\alias{plotato_figure}
\alias{plotato_from_json}
\alias{plt_to_json}
\alias{plt_apply_patch}
\alias{format.plotato_figure}
\alias{print.plotato_figure}
\alias{as.character.plotato_figure}
\title{Create, Inspect, and Serialize Plotato Figures}
\description{
Create a new multi-panel Plotato figure, round-trip a figure specification through
JSON, apply an RFC 6902 JSON Patch, or inspect a figure via S3 methods.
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
\item{nrows}{Positive integer number of subplot rows.}
\item{ncols}{Positive integer number of subplot columns.}
\item{width}{Optional figure width in inches (\code{NULL} or \code{0} for automatic sizing).}
\item{height}{Optional figure height in inches (\code{NULL} or \code{0} for automatic sizing).}
\item{dpi}{Dots per inch used for raster exports (default \code{150}).}
\item{json}{Length-1 character string containing a serialized \code{FigureSpec} JSON document.}
\item{fig}{A \code{plotato_figure} object.}
\item{patch_json}{Length-1 character string containing an RFC 6902 JSON Patch array.}
\item{x}{A \code{plotato_figure} object.}
\item{...}{Additional arguments (unused).}
}
\value{
\code{plotato_figure()} and \code{plotato_from_json()} return a \code{plotato_figure}
S3 object. \code{plt_to_json()}, \code{format()}, and \code{as.character()} return
character scalars. \code{plt_apply_patch()} and \code{print()} return the figure invisibly.
}
\examples{
\dontrun{
fig <- plotato_figure(1, 2, width = 7, height = 3)
print(fig)
js <- plt_to_json(fig)
fig2 <- plotato_from_json(js)
}
}
