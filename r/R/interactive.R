# Internal helper: convert 1-based R axis index vector to 0-based C integer vector
resolve_axes_vec <- function(axes) {
  if (is.null(axes) || length(axes) == 0L) {
    return(integer(0L))
  }
  if (!is.numeric(axes) || anyNA(axes) || any(axes < 1)) {
    stop("`axes` must be a vector of positive 1-based integer axis indices.", call. = FALSE)
  }
  as.integer(axes) - 1L
}

# Internal helper: encode a character vector of dropdown options as a JSON array
encode_options_json <- function(options) {
  if (length(options) == 1L && is.character(options) && startsWith(trimws(options), "[")) {
    return(options)
  }
  opts <- as.character(options)
  escaped <- gsub("\\\\", "\\\\\\\\", opts)
  escaped <- gsub("\"", "\\\\\"", escaped, fixed = TRUE)
  paste0("[", paste0("\"", escaped, "\"", collapse = ","), "]")
}

#' Add a Declarative Interactive Slider Control
#'
#' Attaches a numeric range slider (with optional play/pause animation controls)
#' to a `plotato_figure`'s interactive specification.
#'
#' @param fig A `plotato_figure` object.
#' @param id Unique control identifier string.
#' @param vmin Minimum numeric slider value.
#' @param vmax Maximum numeric slider value.
#' @param step Step increment (`NULL` defaults to `(vmax - vmin) / 100`).
#' @param value Initial numeric value (`NULL` defaults to `vmin`).
#' @param label Display label (`NULL` defaults to `id`).
#' @param play Logical; attach a playback transport when `TRUE`.
#' @param fps Playback frame rate in frames per second when `play = TRUE`.
#' @param bindings_json Optional JSON array of declarative `ControlBinding` objects.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' phase <- seq(0, 2 * pi, length.out = 100)
#' fig <- plotato_figure(width = 5.8, height = 3.5) |>
#'   plt_plot(phase, sin(phase), color = "#1b6ca8", label = "Carrier") |>
#'   plt_format(title = "Interactive Phase Sweep", xlabel = "Phase (rad)", ylabel = "Amplitude") |>
#'   plt_add_slider("phase", 0, 2 * pi, step = 0.1, value = 0, label = "Phase (rad)", play = TRUE, fps = 20)
#' html <- plt_to_html(fig)
plt_add_slider <- function(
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
) {
  vmin <- as.numeric(vmin)
  vmax <- as.numeric(vmax)
  step_val <- if (is.null(step)) {
    if (vmax > vmin) (vmax - vmin) / 100.0 else 1.0
  } else {
    as.numeric(step)
  }
  init_val <- if (is.null(value)) vmin else as.numeric(value)
  lbl <- if (is.null(label)) as.character(id) else as.character(label)
  play_fps <- if (isTRUE(play)) as.numeric(fps) else 0.0
  .Call(
    C_plotato_add_slider,
    assert_figure(fig),
    as.character(id),
    lbl,
    vmin,
    vmax,
    step_val,
    init_val,
    play_fps,
    bindings_json
  )
  invisible(fig)
}

#' Add a Declarative Interactive Toggle Control
#'
#' Attaches a boolean checkbox/switch control to a `plotato_figure` for toggling
#' visual layers, gridlines, or scales in HTML exports.
#'
#' @param fig A `plotato_figure` object.
#' @param id Unique control identifier string.
#' @param label Display label (`NULL` defaults to `id`).
#' @param value Initial logical state (`FALSE` by default).
#' @param bindings_json Optional JSON array of declarative `ControlBinding` objects.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' t <- seq(0, 20, length.out = 100)
#' fig <- plotato_figure(width = 5.6, height = 3.4) |>
#'   plt_plot(t, exp(-0.15 * t), color = "#2b5b84", label = "Decay") |>
#'   plt_format(title = "Exponential Decay", xlabel = "Time (s)", ylabel = "Intensity") |>
#'   plt_add_toggle("show_grid", label = "Show Grid", value = TRUE)
#' html <- plt_to_html(fig)
plt_add_toggle <- function(fig, id, label = NULL, value = FALSE, bindings_json = NULL) {
  lbl <- if (is.null(label)) as.character(id) else as.character(label)
  .Call(
    C_plotato_add_toggle,
    assert_figure(fig),
    as.character(id),
    lbl,
    isTRUE(value),
    bindings_json
  )
  invisible(fig)
}

#' Add a Declarative Interactive Dropdown Control
#'
#' Attaches a dropdown menu control to a `plotato_figure` for selecting among
#' discrete modes, cohorts, or colormaps in HTML exports.
#'
#' @param fig A `plotato_figure` object.
#' @param id Unique control identifier string.
#' @param options Character vector of option strings or a pre-encoded JSON array.
#' @param selected Optional initially selected option value (`NULL` uses the first option).
#' @param label Display label (`NULL` defaults to `id`).
#' @param bindings_json Optional JSON array of declarative `ControlBinding` objects.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' grid <- outer(seq(-2, 2, length.out = 24), seq(-2, 2, length.out = 24), function(x, y) exp(-(x^2 + y^2)))
#' fig <- plotato_figure(width = 5.6, height = 4.0) |>
#'   plt_heatmap(grid, cmap = "Viridis") |>
#'   plt_format(title = "Interactive Heatmap", xlabel = "X", ylabel = "Y") |>
#'   plt_add_dropdown("cmap", c("Viridis", "Inferno", "Magma"), selected = "Viridis", label = "Colormap")
#' html <- plt_to_html(fig)
plt_add_dropdown <- function(
  fig,
  id,
  options,
  selected = NULL,
  label = NULL,
  bindings_json = NULL
) {
  lbl <- if (is.null(label)) as.character(id) else as.character(label)
  opts_json <- encode_options_json(options)
  sel <- if (is.null(selected)) NULL else as.character(selected)
  .Call(
    C_plotato_add_dropdown,
    assert_figure(fig),
    as.character(id),
    lbl,
    opts_json,
    sel,
    bindings_json
  )
  invisible(fig)
}

#' Register a Precomputed Interactive Keyframe Track
#'
#' Attaches a `KeyframeTrackSpec` JSON animation payload driven by a slider
#' control for smooth client-side timeline scrubbing.
#'
#' @param fig A `plotato_figure` object.
#' @param track_json UTF-8 JSON string describing a `KeyframeTrackSpec`.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' x <- seq(0, 6, length.out = 80)
#' track <- '{"control_id":"time","keyframes":[{"value":0.0,"patches":[]},{"value":1.0,"patches":[]}]}'
#' fig <- plotato_figure(width = 5.6, height = 3.4) |>
#'   plt_plot(x, sin(x), color = "#1b6ca8") |>
#'   plt_add_slider("time", 0, 1, step = 0.5, value = 0, label = "Time", play = TRUE) |>
#'   plt_add_keyframes(track)
plt_add_keyframes <- function(fig, track_json) {
  .Call(C_plotato_add_keyframes, assert_figure(fig), as.character(track_json))
  invisible(fig)
}

#' Link Interactive 2D Pan/Zoom Across Subplots
#'
#' Synchronizes interactive 2D viewport pan and zoom gestures across the
#' specified subplot panels.
#'
#' @param fig A `plotato_figure` object.
#' @param axes Positive 1-based integer vector of subplot indices to link.
#' @param x Logical; synchronize X-axis limits when `TRUE`.
#' @param y Logical; synchronize Y-axis limits when `TRUE`.
#' @param id Optional link group identifier string.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' t <- seq(0, 12, length.out = 120)
#' fig <- plotato_figure(1L, 2L, width = 7.4, height = 3.4) |>
#'   plt_plot(t, sin(t), ax = 1L, color = "#1b6ca8") |>
#'   plt_plot(t, cos(t), ax = 2L, color = "#d95f02") |>
#'   plt_format(ax = 1L, title = "Position", xlabel = "Time (s)", ylabel = "x (m)") |>
#'   plt_format(ax = 2L, title = "Velocity", xlabel = "Time (s)", ylabel = "v (m/s)") |>
#'   plt_link_axes(c(1L, 2L), x = TRUE, y = FALSE, id = "time_sync")
plt_link_axes <- function(fig, axes, x = TRUE, y = TRUE, id = NULL) {
  .Call(
    C_plotato_link_axes,
    assert_figure(fig),
    id,
    resolve_axes_vec(axes),
    isTRUE(x),
    isTRUE(y)
  )
  invisible(fig)
}

#' Link Interactive 3D / Globe3D Camera Orbits Across Subplots
#'
#' Synchronizes 3D orbital camera rotation (and optionally zoom distance and
#' field of view) across multiple 3D subplot panels.
#'
#' @param fig A `plotato_figure` object.
#' @param axes Positive 1-based integer vector of 3D subplot indices to link.
#' @param sync_distance Logical; synchronize camera distance when `TRUE`.
#' @param sync_fov Logical; synchronize camera FOV when `TRUE`.
#' @param id Optional camera link group identifier string.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' theta <- seq(0, 4 * pi, length.out = 80)
#' pts <- cbind(cos(theta), sin(theta), theta / (4 * pi))
#' fig <- plotato_figure(1L, 2L, width = 7.8, height = 3.8) |>
#'   plt_points3d(pts, ax = 1L, values = pts[, 3L], cmap = "Viridis") |>
#'   plt_points3d(pts, ax = 2L, values = pts[, 1L], cmap = "Plasma") |>
#'   plt_link_cameras(c(1L, 2L), sync_distance = TRUE, id = "helix_cameras")
plt_link_cameras <- function(fig, axes, sync_distance = TRUE, sync_fov = FALSE, id = NULL) {
  .Call(
    C_plotato_link_cameras,
    assert_figure(fig),
    id,
    resolve_axes_vec(axes),
    isTRUE(sync_distance),
    isTRUE(sync_fov)
  )
  invisible(fig)
}

#' Enable a Declarative Box/Lasso Selection Brush
#'
#' Activates interactive cross-filtering selection brushing across one or more
#' 2D subplots so selected observations remain highlighted while unselected
#' points dim to `unselected_alpha`.
#'
#' @param fig A `plotato_figure` object.
#' @param axes Optional 1-based integer vector of participating subplots (`NULL` = all 2D subplots).
#' @param mode Default brush mode: `"box"` or `"lasso"`.
#' @param linked Logical; link point selection across subplots when `TRUE`.
#' @param unselected_alpha Opacity of unselected points in `[0, 1]` (default `0.20`).
#' @param id Optional brush identifier string.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' idx <- seq_len(45)
#' x <- 0.25 * idx
#' y1 <- sin(x) + 0.15 * cos(2.5 * x)
#' y2 <- cos(x) - 0.15 * sin(1.8 * x)
#' fig <- plotato_figure(1L, 2L, width = 7.4, height = 3.4) |>
#'   plt_scatter(x, y1, ax = 1L, size = 28, color = "#1b6ca8") |>
#'   plt_scatter(x, y2, ax = 2L, size = 28, color = "#1b9e77") |>
#'   plt_enable_brush(axes = c(1L, 2L), mode = "box", linked = TRUE, unselected_alpha = 0.18)
plt_enable_brush <- function(
  fig,
  axes = NULL,
  mode = "box",
  linked = TRUE,
  unselected_alpha = 0.20,
  id = NULL
) {
  .Call(
    C_plotato_enable_brush,
    assert_figure(fig),
    id,
    resolve_axes_vec(axes),
    as.character(mode),
    isTRUE(linked),
    as.numeric(unselected_alpha)
  )
  invisible(fig)
}

#' Replace or Clear a Figure's Declarative InteractiveSpec JSON
#'
#' Replaces the complete declarative `InteractiveSpec` attached to `fig` from a
#' UTF-8 JSON string, or clears all interactive state when `interactive_json`
#' is `NULL`.
#'
#' @param fig A `plotato_figure` object.
#' @param interactive_json UTF-8 JSON string for `InteractiveSpec`, or `NULL` to clear.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' x <- seq(0, 6, length.out = 60)
#' fig <- plotato_figure(width = 5.6, height = 3.4) |>
#'   plt_plot(x, cos(x), color = "#2b5b84") |>
#'   plt_add_toggle("grid", label = "Grid", value = TRUE)
#' saved_spec <- plt_interactive_json(fig)
#' fig <- plt_set_interactive_json(fig, saved_spec)
plt_set_interactive_json <- function(fig, interactive_json = NULL) {
  .Call(C_plotato_set_interactive_json, assert_figure(fig), interactive_json)
  invisible(fig)
}

#' Query a Figure's Declarative InteractiveSpec JSON
#'
#' Serializes the controls, linked axes, linked 3D cameras, brushes, and
#' keyframe tracks attached to `fig` into a UTF-8 JSON string (or `"null"` when
#' unset).
#'
#' @param fig A `plotato_figure` object.
#'
#' @return A UTF-8 JSON character scalar.
#' @examples
#' x <- seq(0, 8, length.out = 80)
#' fig <- plotato_figure(width = 5.6, height = 3.4) |>
#'   plt_plot(x, sin(x), color = "#1b6ca8") |>
#'   plt_add_slider("freq", 0.5, 4.0, step = 0.25, value = 1.0, label = "Frequency (Hz)")
#' spec_json <- plt_interactive_json(fig)
plt_interactive_json <- function(fig) {
  .Call(C_plotato_get_interactive_json, assert_figure(fig))
}
