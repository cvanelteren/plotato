\name{plt_interactive}
\alias{plt_add_slider}
\alias{plt_add_toggle}
\alias{plt_add_dropdown}
\alias{plt_add_keyframes}
\alias{plt_link_axes}
\alias{plt_link_cameras}
\alias{plt_enable_brush}
\alias{plt_set_interactive_json}
\alias{plt_interactive_json}
\title{Declarative Interactive Controls, Links, Brushes, and Keyframes}
\description{
Attach declarative interactive controls (sliders, toggles, dropdowns), synchronized
2D/3D subplot links, box/lasso selection brushes, and precomputed keyframe tracks to a
\code{plotato_figure}. Static publication exports (SVG, PDF, PNG, TIFF) ignore
interactive metadata and remain byte-for-byte identical.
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

plt_link_axes(fig, axes, x = TRUE, y = TRUE, id = NULL)

plt_link_cameras(fig, axes, sync_distance = TRUE, sync_fov = FALSE, id = NULL)

plt_enable_brush(
  fig,
  axes = NULL,
  mode = "box",
  linked = TRUE,
  unselected_alpha = 0.20,
  id = NULL
)

plt_set_interactive_json(fig, interactive_json = NULL)

plt_interactive_json(fig)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{id}{Control, link, or brush identifier string.}
\item{vmin}{Minimum numeric slider bound.}
\item{vmax}{Maximum numeric slider bound.}
\item{step}{Optional numeric step size (\code{NULL} defaults to \code{(vmax - vmin) / 100}).}
\item{value}{Initial control value.}
\item{label}{Optional human-readable display label.}
\item{play}{Logical; attach playback transport controls when \code{TRUE}.}
\item{fps}{Playback frames per second when \code{play = TRUE}.}
\item{bindings_json}{Optional UTF-8 JSON array of declarative \code{ControlBinding} specs.}
\item{options}{Character vector of dropdown options or pre-encoded JSON array.}
\item{selected}{Optional initially selected option value.}
\item{track_json}{UTF-8 JSON string describing a \code{KeyframeTrackSpec}.}
\item{axes}{Positive 1-based integer vector of subplot indices (\code{NULL} selects all 2D subplots for brushes).}
\item{x}{Logical; link X-axis pan/zoom when \code{TRUE}.}
\item{y}{Logical; link Y-axis pan/zoom when \code{TRUE}.}
\item{sync_distance}{Logical; synchronize 3D camera distance when \code{TRUE}.}
\item{sync_fov}{Logical; synchronize 3D camera field-of-view when \code{TRUE}.}
\item{mode}{Default brush selection mode: \code{"box"} or \code{"lasso"}.}
\item{linked}{Logical; link brush selections across subplots when \code{TRUE}.}
\item{unselected_alpha}{Opacity in \code{[0, 1]} applied to unselected points.}
\item{interactive_json}{UTF-8 JSON string for a complete \code{InteractiveSpec}, or \code{NULL} to clear.}
}
\value{
Builder functions return the modified \code{plotato_figure} invisibly.
\code{plt_interactive_json()} returns a UTF-8 JSON character scalar.
}
\examples{
\dontrun{
fig <- plotato_figure(1, 2) |>
  plt_plot(1:5, (1:5)^2, ax = 1) |>
  plt_scatter(1:5, 5:1, ax = 2) |>
  plt_add_slider("t", 0, 10, step = 0.5, play = TRUE) |>
  plt_link_axes(c(1L, 2L), x = TRUE, y = FALSE) |>
  plt_enable_brush(mode = "lasso", linked = TRUE)
}
}
