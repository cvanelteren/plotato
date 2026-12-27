\name{plt_stream}
\alias{plt_stream_line}
\alias{plt_stream_plot}
\alias{plt_stream_push}
\alias{plt_stream_push_batch}
\alias{plt_stream_clear}
\alias{plt_stream_sync}
\alias{plt_stream_delta_json}
\title{High-Frequency Ring-Buffer Streaming Telemetry Plots}
\description{
Register fixed-capacity ring-buffer streaming channels on a \code{plotato_figure}, push scalar or batch \code{(x, y)} telemetry samples with zero allocation overhead, synchronize downsampled lines in place, and emit incremental JSON \code{StreamDeltaBatch} payloads.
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
\item{fig}{A \code{plotato_figure} object.}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{capacity}{Fixed ring-buffer sample capacity (default \code{4096L}).}
\item{window}{Optional sliding x-window width (\code{NaN} disables windowing).}
\item{label}{Optional channel legend label.}
\item{color}{Optional line color string.}
\item{linewidth}{Line width in points (\code{0} for theme default).}
\item{downsample}{Downsampling method (\code{"minmax"} or \code{"lttb"}).}
\item{max_points}{Maximum rendered points per sync (\code{2048L} default).}
\item{width}{Optional figure width in inches when \code{fig} is \code{NULL}.}
\item{height}{Optional figure height in inches when \code{fig} is \code{NULL}.}
\item{dpi}{Figure DPI when \code{fig} is \code{NULL} (default \code{150}).}
\item{stream_id}{Numeric stream ID from \code{plt_stream_line()} (or \code{x} when \code{fig} is a \code{plotato_stream}).}
\item{x}{Numeric x coordinate (or \code{y} when \code{fig} is a \code{plotato_stream}).}
\item{y}{Optional numeric y measurement.}
\item{target_points}{Optional downsampling vertex budget override (\code{0L} uses stream default).}
}
\value{
\code{plt_stream_line()} returns a numeric \code{stream_id}. \code{plt_stream_plot()} returns a \code{plotato_stream} handle. \code{plt_stream_push()}, \code{plt_stream_push_batch()}, and \code{plt_stream_clear()} return \code{fig} invisibly. \code{plt_stream_sync()} returns a logical scalar. \code{plt_stream_delta_json()} returns a UTF-8 JSON character scalar.
}
\examples{
\dontrun{
sp <- plt_stream_plot(
  capacity = 4096L, window = 10.0, label = "ECG Lead II",
  color = "#1b6ca8", linewidth = 1.4, downsample = "minmax", width = 6.2,
    height = 3.4
)
t_sec <- seq(0, 6, length.out = 300)
ecg <- sin(2 * pi * 1.2 * t_sec) + 0.25 * sin(2 * pi * 6.0 * t_sec)
plt_stream_push_batch(sp, t_sec, ecg)
plt_stream_push(sp, 6.02, 0.18)
bounds_changed <- plt_stream_sync(sp, target_points = 512L)
delta_json <- plt_stream_delta_json(sp)
plt_stream_clear(sp)
}
}
