\name{plt_interactive_links}
\alias{plt_link_axes}
\alias{plt_link_cameras}
\alias{plt_enable_brush}
\alias{plt_set_interactive_json}
\alias{plt_interactive_json}
\title{Linked Viewports, Linked 3D Cameras, Selection Brushing, and InteractiveSpec JSON}
\description{
Link interactive 2D pan/zoom viewports or 3D camera orbits across subplots, enable cross-filtering box/lasso selection brushing, and inspect or replace a figure's serialized \code{InteractiveSpec} JSON payload.
}
\usage{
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
\item{axes}{Positive 1-based integer vector of subplot indices to link.}
\item{x}{Logical; synchronize X-axis limits when \code{TRUE}.}
\item{y}{Logical; synchronize Y-axis limits when \code{TRUE}.}
\item{id}{Optional link group identifier string.}
\item{sync_distance}{Logical; synchronize camera distance when \code{TRUE}.}
\item{sync_fov}{Logical; synchronize camera FOV when \code{TRUE}.}
\item{mode}{Default brush mode: \code{"box"} or \code{"lasso"}.}
\item{linked}{Logical; link point selection across subplots when \code{TRUE}.}
\item{unselected_alpha}{Opacity of unselected points in \code{[0, 1]} (default \code{0.20}).}
\item{interactive_json}{UTF-8 JSON string for \code{InteractiveSpec}, or \code{NULL} to clear.}
}
\value{
Mutators return the modified \code{plotato_figure} invisibly. \code{plt_interactive_json()} returns a UTF-8 JSON character scalar.
}
\examples{
\dontrun{
idx <- seq_len(50)
t_s <- 0.25 * idx
y1 <- sin(t_s) + 0.12 * cos(2.5 * t_s)
y2 <- cos(t_s) - 0.12 * sin(1.8 * t_s)
fig <- plotato_figure(1L, 2L, width = 7.6, height = 3.5) |>
  plt_scatter(t_s, y1, ax = 1L, size = 28, color = "#1b6ca8") |>
  plt_scatter(t_s, y2, ax = 2L, size = 28, color = "#1b9e77") |>
  plt_format(ax = 1L, title = "Channel A", xlabel = "Time (s)",
    ylabel = "Signal A") |>
  plt_format(ax = 2L, title = "Channel B", xlabel = "Time (s)",
    ylabel = "Signal B") |>
  plt_link_axes(c(1L, 2L), x = TRUE, y = FALSE, id = "sync_time") |>
  plt_enable_brush(axes = c(1L, 2L), mode = "box", linked = TRUE,
    unselected_alpha = 0.18)
spec_json <- plt_interactive_json(fig)
fig <- plt_set_interactive_json(fig, spec_json)
}
}
