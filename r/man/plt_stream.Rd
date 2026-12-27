\name{plt_stream_line}
\alias{plt_stream_line}
\alias{plt_stream_plot}
\alias{plt_stream_push}
\alias{plt_stream_push_batch}
\alias{plt_stream_clear}
\alias{plt_stream_sync}
\alias{plt_stream_delta_json}
\title{High-Frequency Streaming Telemetry Ring Buffers}
\description{
Register fixed-capacity ring-buffer telemetry lines on a \code{plotato_figure},
push scalar or batch samples without heap reallocation, synchronize downsampled
series into the figure scene graph, and emit JSON \code{StreamDeltaBatch} payloads.
}
\usage{
plt_stream_line(
  fig,
  ax = 1L,
  capacity = 4096L,
  window = NaN,
  label = NULL,
  color = NULL,
  linewidth = 0.0,
  downsample = "minmax",
  max_points = 2048L
)

plt_stream_plot(
  fig = NULL,
  ax = 1L,
  capacity = 4096L,
  window = NaN,
  label = NULL,
  color = NULL,
  linewidth = 0.0,
  downsample = "minmax",
  max_points = 2048L,
  width = NULL,
  height = NULL,
  dpi = 150
)

plt_stream_push(fig, stream_id, x, y = NULL)

plt_stream_push_batch(fig, stream_id, x, y = NULL)

plt_stream_clear(fig, stream_id = NULL)

plt_stream_sync(fig, target_points = 0L)

plt_stream_delta_json(fig, target_points = 0L)
}
\arguments{
\item{fig}{A \code{plotato_figure} or \code{plotato_stream} object (or \code{NULL} in \code{plt_stream_plot()} to create a new figure).}
\item{ax}{1-based integer subplot index (default \code{1L}).}
\item{capacity}{Fixed ring-buffer sample capacity.}
\item{window}{Optional sliding x-window width (\code{NaN} disables windowing).}
\item{label}{Optional legend label.}
\item{color}{Optional line color string.}
\item{linewidth}{Line width in points (\code{0} for theme default).}
\item{downsample}{Downsampling algorithm (\code{"minmax"} or \code{"lttb"}).}
\item{max_points}{Downsampling point budget per sync.}
\item{width, height}{Optional figure dimensions in inches when \code{fig = NULL}.}
\item{dpi}{Figure DPI when \code{fig = NULL}.}
\item{stream_id}{Numeric stream ID returned by \code{plt_stream_line()} (omit when passing a \code{plotato_stream} handle as \code{fig}).}
\item{x, y}{Scalar or numeric vector telemetry coordinates.}
\item{target_points}{Optional downsampling point budget override (\code{0L} uses stream default).}
}
\value{
\code{plt_stream_line()} returns the numeric \code{stream_id}.
\code{plt_stream_plot()} returns a \code{plotato_stream} handle.
\code{plt_stream_push()}, \code{plt_stream_push_batch()}, and \code{plt_stream_clear()} return \code{fig} invisibly.
\code{plt_stream_sync()} returns a logical scalar indicating whether axis layout bounds changed.
\code{plt_stream_delta_json()} returns a UTF-8 JSON string.
}
\examples{
\dontrun{
sp <- plt_stream_plot(capacity = 1024, window = 10, label = "signal")
plt_stream_push_batch(sp, seq(0, 5, length.out = 50), sin(seq(0, 5, length.out = 50)))
plt_stream_sync(sp)
svg <- plt_to_svg(sp$fig)
}
}
