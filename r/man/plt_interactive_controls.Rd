\name{plt_interactive_controls}
\alias{plt_add_slider}
\alias{plt_add_toggle}
\alias{plt_add_dropdown}
\alias{plt_add_keyframes}
\title{Declarative Interactive Controls and Keyframe Animation Tracks}
\description{
Attach declarative numeric sliders (with optional play/pause playback), boolean toggle switches, dropdown selectors, and precomputed \code{KeyframeTrackSpec} animation tracks to a \code{plotato_figure} for interactive HTML5 and widget exports.
}
\usage{
plt_add_slider(
  fig,
  id,
  vmin,
  vmax,
  step = NULL,
  value = NULL,
  label = NULL,
  play = FALSE,
  fps = 24.0,
  bindings_json = NULL
)

plt_add_toggle(fig, id, label = NULL, value = FALSE, bindings_json = NULL)

plt_add_dropdown(
  fig,
  id,
  options,
  selected = NULL,
  label = NULL,
  bindings_json = NULL
)

plt_add_keyframes(fig, track_json)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{id}{Unique control identifier string.}
\item{vmin}{Minimum numeric slider value.}
\item{vmax}{Maximum numeric slider value.}
\item{step}{Step increment (\code{NULL} defaults to \code{(vmax - vmin) / 100}).}
\item{value}{Initial numeric value (\code{NULL} defaults to \code{vmin}).}
\item{label}{Display label (\code{NULL} defaults to \code{id}).}
\item{play}{Logical; attach a playback transport when \code{TRUE}.}
\item{fps}{Playback frame rate in frames per second when \code{play = TRUE}.}
\item{bindings_json}{Optional JSON array of declarative \code{ControlBinding} objects.}
\item{options}{Character vector of option strings or a pre-encoded JSON array.}
\item{selected}{Optional initially selected option value (\code{NULL} uses the first option).}
\item{track_json}{UTF-8 JSON string describing a \code{KeyframeTrackSpec}.}
}
\value{
Each interactive control builder returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
phase <- seq(0, 2 * pi, length.out = 120)
track <- paste0(
  '{"control_id":"phase","keyframes":[',
  '{"value":0.0,"patches":[]},{"value":3.14,"patches":[]}]}'
)
fig <- plotato_figure(width = 6.0, height = 3.6) |>
  plt_plot(phase, sin(phase), color = "#1b6ca8", label = "Carrier") |>
  plt_format(title = "Interactive Wave Explorer", xlabel = "Phase (rad)",
    ylabel = "Amplitude") |>
  plt_add_slider("phase", 0, 2 * pi, step = 0.1, value = 0, label = "Phase (rad)",
    play = TRUE, fps = 20) |>
  plt_add_toggle("show_grid", label = "Show Grid", value = TRUE) |>
  plt_add_dropdown("cmap", c("Viridis", "Inferno", "Magma"), selected = "Viridis",
    label = "Palette") |>
  plt_add_keyframes(track)
html_doc <- plt_to_html(fig)
}
}
