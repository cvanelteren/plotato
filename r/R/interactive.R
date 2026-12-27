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
#' @param fig A `plotato_figure` object.
#' @param id Unique control identifier string.
#' @param label Display label (`NULL` defaults to `id`).
#' @param value Initial logical state (`FALSE` by default).
#' @param bindings_json Optional JSON array of declarative `ControlBinding` objects.
#'
#' @return The modified `plotato_figure`, invisibly.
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
#' @param fig A `plotato_figure` object.
#' @param id Unique control identifier string.
#' @param options Character vector of option strings or a pre-encoded JSON array.
#' @param selected Optional initially selected option value (`NULL` uses the first option).
#' @param label Display label (`NULL` defaults to `id`).
#' @param bindings_json Optional JSON array of declarative `ControlBinding` objects.
#'
#' @return The modified `plotato_figure`, invisibly.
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
#' @param fig A `plotato_figure` object.
#' @param track_json UTF-8 JSON string describing a `KeyframeTrackSpec`.
#'
#' @return The modified `plotato_figure`, invisibly.
plt_add_keyframes <- function(fig, track_json) {
  .Call(C_plotato_add_keyframes, assert_figure(fig), as.character(track_json))
  invisible(fig)
}

#' Link Interactive 2D Pan/Zoom Across Subplots
#'
#' @param fig A `plotato_figure` object.
#' @param axes Positive 1-based integer vector of subplot indices to link.
#' @param x Logical; synchronize X-axis limits when `TRUE`.
#' @param y Logical; synchronize Y-axis limits when `TRUE`.
#' @param id Optional link group identifier string.
#'
#' @return The modified `plotato_figure`, invisibly.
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
#' @param fig A `plotato_figure` object.
#' @param axes Positive 1-based integer vector of 3D subplot indices to link.
#' @param sync_distance Logical; synchronize camera distance when `TRUE`.
#' @param sync_fov Logical; synchronize camera FOV when `TRUE`.
#' @param id Optional camera link group identifier string.
#'
#' @return The modified `plotato_figure`, invisibly.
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
#' @param fig A `plotato_figure` object.
#' @param axes Optional 1-based integer vector of participating subplots (`NULL` = all 2D subplots).
#' @param mode Default brush mode: `"box"` or `"lasso"`.
#' @param linked Logical; link point selection across subplots when `TRUE`.
#' @param unselected_alpha Opacity of unselected points in `[0, 1]` (default `0.20`).
#' @param id Optional brush identifier string.
#'
#' @return The modified `plotato_figure`, invisibly.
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

#' Set or Query a Figure's Declarative InteractiveSpec JSON
#'
#' @param fig A `plotato_figure` object.
#' @param interactive_json UTF-8 JSON string for `InteractiveSpec`, or `NULL` to clear.
#'
#' @return `plt_set_interactive_json()` returns `fig` invisibly;
#'   `plt_interactive_json()` returns a UTF-8 JSON character scalar.
plt_set_interactive_json <- function(fig, interactive_json = NULL) {
  .Call(C_plotato_set_interactive_json, assert_figure(fig), interactive_json)
  invisible(fig)
}

#' @rdname plt_set_interactive_json
plt_interactive_json <- function(fig) {
  .Call(C_plotato_get_interactive_json, assert_figure(fig))
}
