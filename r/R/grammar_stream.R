# =========================================================================
# Minimal Zero-Dependency RFC 8259 JSON Serializer
# =========================================================================

plotato_json_escape <- function(s) {
  s <- enc2utf8(as.character(s))
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

plotato_to_json <- function(x, auto_unbox = TRUE) {
  if (is.null(x)) {
    return("null")
  }
  force_array <- inherits(x, "AsIs")
  if (force_array) {
    x <- unclass(x)
  }
  if (is.list(x)) {
    nms <- names(x)
    if (!is.null(nms) && length(x) > 0L && !force_array) {
      parts <- character(0L)
      for (i in seq_along(x)) {
        val <- x[[i]]
        if (is.null(val)) next
        k <- plotato_json_escape(nms[[i]])
        v <- plotato_to_json(val, auto_unbox = auto_unbox)
        parts <- c(parts, paste0(k, ":", v))
      }
      return(paste0("{", paste(parts, collapse = ","), "}"))
    }
    if (length(x) == 0L) {
      return(if (!is.null(nms) && !force_array) "{}" else "[]")
    }
    elems <- vapply(x, plotato_to_json, character(1L), auto_unbox = auto_unbox)
    return(paste0("[", paste(elems, collapse = ","), "]"))
  }
  if (is.logical(x)) {
    encode_lgl <- function(v) if (is.na(v)) "null" else if (v) "true" else "false"
    if (length(x) == 1L && isTRUE(auto_unbox) && !force_array) {
      return(encode_lgl(x[[1L]]))
    }
    return(paste0("[", paste(vapply(x, encode_lgl, character(1L)), collapse = ","), "]"))
  }
  if (is.numeric(x)) {
    encode_num <- function(v) {
      if (is.na(v) || !is.finite(v)) "null"
      else if (is.integer(x)) sprintf("%d", v)
      else formatC(v, digits = 15, format = "g")
    }
    if (length(x) == 1L && isTRUE(auto_unbox) && !force_array) {
      return(encode_num(x[[1L]]))
    }
    return(paste0("[", paste(vapply(x, encode_num, character(1L)), collapse = ","), "]"))
  }
  if (is.character(x) || is.factor(x)) {
    ch <- as.character(x)
    encode_str <- function(v) if (is.na(v)) "null" else plotato_json_escape(v)
    if (length(ch) == 1L && isTRUE(auto_unbox) && !force_array) {
      return(encode_str(ch[[1L]]))
    }
    return(paste0("[", paste(vapply(ch, encode_str, character(1L)), collapse = ","), "]"))
  }
  plotato_json_escape(as.character(x)[[1L]])
}

# =========================================================================
# Declarative Grammar of Graphics & FacetGrid (Rust plotato-grammar engine)
# =========================================================================

assert_grammar <- function(g) {
  if (!inherits(g, "plotato_grammar")) {
    stop("`g` must be a `plotato_grammar` created with `plt_grammar()`.", call. = FALSE)
  }
  g
}

grammar_push_layer <- function(g, layer) {
  g <- assert_grammar(g)
  g$layers[[length(g$layers) + 1L]] <- layer
  g
}

#' Declarative Grammar of Graphics & FacetGrid over R Data Frames
#'
#' Builds a declarative grammar specification over an R `data.frame` (or named list
#' of column vectors) and compiles it directly through Plotato's shared Rust
#' `plotato-grammar` engine via zero-copy columnar FFI.
#'
#' @param data A `data.frame`, named list of equal-length column vectors, or `NULL`
#'   when passing an inline JSON spec directly to `plt_render_grammar()`.
#' @param x,y,color,hue,size,shape,group,ymin,ymax,label Optional aesthetic column names.
#'
#' @return An S3 object of class `"plotato_grammar"`.
plt_grammar <- function(
  data,
  x = NULL,
  y = NULL,
  color = NULL,
  hue = NULL,
  size = NULL,
  shape = NULL,
  group = NULL,
  ymin = NULL,
  ymax = NULL,
  label = NULL
) {
  if (!is.null(data) && !is.list(data)) {
    stop("`data` must be a data.frame, named list of columns, or NULL.", call. = FALSE)
  }
  aes <- list()
  if (!is.null(x)) aes$x <- as.character(x)
  if (!is.null(y)) aes$y <- as.character(y)
  eff_color <- if (!is.null(color)) color else hue
  if (!is.null(eff_color)) aes$color <- as.character(eff_color)
  if (!is.null(size)) aes$size <- as.character(size)
  if (!is.null(shape)) aes$shape <- as.character(shape)
  if (!is.null(group)) aes$group <- as.character(group)
  if (!is.null(ymin)) aes$ymin <- as.character(ymin)
  if (!is.null(ymax)) aes$ymax <- as.character(ymax)
  if (!is.null(label)) aes$label <- as.character(label)

  structure(
    list(
      data = data,
      aes = aes,
      layers = list(),
      facet = list(kind = "none"),
      scales = list(),
      labels = list(),
      theme = list(show_legend = TRUE)
    ),
    class = "plotato_grammar"
  )
}

#' @rdname plt_grammar
#' @param g A `plotato_grammar` object.
#' @param marker Optional marker symbol.
#' @param alpha Optional opacity in `(0, 1]`.
plt_geom_point <- function(g, size = NULL, marker = NULL, alpha = NULL, color = NULL, label = NULL) {
  grammar_push_layer(g, list(
    geom = "point",
    size = if (is.null(size)) NULL else as.numeric(size),
    marker = marker,
    alpha = if (is.null(alpha)) NULL else as.numeric(alpha),
    color = color,
    label = label
  ))
}

#' @rdname plt_grammar
#' @param linewidth Optional line width in points.
#' @param linestyle Optional line style.
#' @param sort_x Logical; sort points by x before drawing.
plt_geom_line <- function(
  g,
  linewidth = NULL,
  linestyle = NULL,
  marker = NULL,
  alpha = NULL,
  color = NULL,
  sort_x = FALSE,
  label = NULL
) {
  grammar_push_layer(g, list(
    geom = "line",
    linewidth = if (is.null(linewidth)) NULL else as.numeric(linewidth),
    linestyle = linestyle,
    marker = marker,
    alpha = if (is.null(alpha)) NULL else as.numeric(alpha),
    color = color,
    sort_x = isTRUE(sort_x),
    label = label
  ))
}

#' @rdname plt_grammar
#' @param width Optional bar/box/violin width.
#' @param position Position adjustment (`"identity"`, `"dodge"`, `"stack"`).
#' @param horizontal Logical; draw horizontal bars.
plt_geom_bar <- function(
  g,
  width = NULL,
  position = "identity",
  horizontal = FALSE,
  alpha = NULL,
  color = NULL,
  label = NULL
) {
  grammar_push_layer(g, list(
    geom = "bar",
    width = if (is.null(width)) NULL else as.numeric(width),
    position = as.character(position),
    horizontal = isTRUE(horizontal),
    alpha = if (is.null(alpha)) NULL else as.numeric(alpha),
    color = color,
    label = label
  ))
}

#' @rdname plt_grammar
#' @param outline Logical; draw area outline stroke.
plt_geom_area <- function(
  g,
  position = "identity",
  alpha = NULL,
  color = NULL,
  outline = TRUE,
  label = NULL
) {
  grammar_push_layer(g, list(
    geom = "area",
    position = as.character(position),
    alpha = if (is.null(alpha)) NULL else as.numeric(alpha),
    color = color,
    outline = isTRUE(outline),
    label = label
  ))
}

#' @rdname plt_grammar
#' @param edgecolor Optional ribbon edge color.
plt_geom_ribbon <- function(g, alpha = NULL, color = NULL, edgecolor = NULL, label = NULL) {
  grammar_push_layer(g, list(
    geom = "ribbon",
    alpha = if (is.null(alpha)) NULL else as.numeric(alpha),
    color = color,
    edgecolor = edgecolor,
    label = label
  ))
}

#' @rdname plt_grammar
#' @param bins Integer bin count (`0L` for automatic).
#' @param density Logical; normalize histogram to PDF.
#' @param cumulative Logical; draw cumulative histogram.
plt_geom_hist <- function(
  g,
  bins = 0L,
  density = FALSE,
  cumulative = FALSE,
  alpha = NULL,
  color = NULL,
  label = NULL
) {
  grammar_push_layer(g, list(
    geom = "hist",
    bins = as.integer(bins),
    density = isTRUE(density),
    cumulative = isTRUE(cumulative),
    alpha = if (is.null(alpha)) NULL else as.numeric(alpha),
    color = color,
    label = label
  ))
}

#' @rdname plt_grammar
#' @param show_fliers Logical; show outlier fliers.
#' @param show_means Logical; show group means.
plt_geom_box <- function(
  g,
  width = NULL,
  show_fliers = TRUE,
  show_means = FALSE,
  alpha = NULL,
  color = NULL,
  label = NULL
) {
  grammar_push_layer(g, list(
    geom = "box",
    width = if (is.null(width)) NULL else as.numeric(width),
    show_fliers = isTRUE(show_fliers),
    show_means = isTRUE(show_means),
    alpha = if (is.null(alpha)) NULL else as.numeric(alpha),
    color = color,
    label = label
  ))
}

#' @rdname plt_grammar
#' @param show_box Logical; draw inner box inside violin.
#' @param show_median Logical; draw median marker inside violin.
plt_geom_violin <- function(
  g,
  width = NULL,
  show_box = TRUE,
  show_median = TRUE,
  alpha = NULL,
  color = NULL,
  label = NULL
) {
  grammar_push_layer(g, list(
    geom = "violin",
    width = if (is.null(width)) NULL else as.numeric(width),
    show_box = isTRUE(show_box),
    show_median = isTRUE(show_median),
    alpha = if (is.null(alpha)) NULL else as.numeric(alpha),
    color = color,
    label = label
  ))
}

#' @rdname plt_grammar
#' @param method Smoother method (`"ols"`, `"loess"`, or `"rolling"`).
#' @param span LOESS smoothing span.
#' @param window Rolling window size.
#' @param se Logical; draw confidence interval band.
plt_geom_smooth <- function(
  g,
  method = "ols",
  span = 0.75,
  window = 5L,
  se = TRUE,
  linewidth = NULL,
  alpha = NULL,
  color = NULL,
  label = NULL
) {
  m <- tolower(as.character(method))
  method_obj <- if (identical(m, "loess")) {
    list(kind = "loess", span = as.numeric(span))
  } else if (identical(m, "rolling")) {
    list(kind = "rolling", window = as.integer(window))
  } else {
    list(kind = "ols")
  }
  grammar_push_layer(g, list(
    geom = "smooth",
    method = method_obj,
    se = isTRUE(se),
    linewidth = if (is.null(linewidth)) NULL else as.numeric(linewidth),
    alpha = if (is.null(alpha)) NULL else as.numeric(alpha),
    color = color,
    label = label
  ))
}

#' @rdname plt_grammar
#' @param yintercept Horizontal reference line y-intercept.
plt_geom_hline <- function(
  g,
  yintercept,
  color = NULL,
  linewidth = NULL,
  linestyle = NULL,
  alpha = NULL,
  label = NULL
) {
  grammar_push_layer(g, list(
    geom = "h_line",
    yintercept = as.numeric(yintercept),
    color = color,
    linewidth = if (is.null(linewidth)) NULL else as.numeric(linewidth),
    linestyle = linestyle,
    alpha = if (is.null(alpha)) NULL else as.numeric(alpha),
    label = label
  ))
}

#' @rdname plt_grammar
#' @param xintercept Vertical reference line x-intercept.
plt_geom_vline <- function(
  g,
  xintercept,
  color = NULL,
  linewidth = NULL,
  linestyle = NULL,
  alpha = NULL,
  label = NULL
) {
  grammar_push_layer(g, list(
    geom = "v_line",
    xintercept = as.numeric(xintercept),
    color = color,
    linewidth = if (is.null(linewidth)) NULL else as.numeric(linewidth),
    linestyle = linestyle,
    alpha = if (is.null(alpha)) NULL else as.numeric(alpha),
    label = label
  ))
}

#' @rdname plt_grammar
#' @param rows,cols Optional facet row and column variable names.
#' @param share_x,share_y Logical; share x/y axis scales across grid facets.
#' @param row_order,col_order Optional explicit level orderings.
#' @param margin_titles Logical; draw margin facet titles.
plt_facet_grid <- function(
  g,
  rows = NULL,
  cols = NULL,
  share_x = TRUE,
  share_y = TRUE,
  row_order = NULL,
  col_order = NULL,
  margin_titles = NULL
) {
  g <- assert_grammar(g)
  mt <- if (is.null(margin_titles)) (!is.null(rows) && !is.null(cols)) else isTRUE(margin_titles)
  g$facet <- list(
    kind = "grid",
    rows = if (is.null(rows)) NULL else as.character(rows),
    cols = if (is.null(cols)) NULL else as.character(cols),
    share_x = isTRUE(share_x),
    share_y = isTRUE(share_y),
    row_order = if (is.null(row_order)) NULL else I(as.character(row_order)),
    col_order = if (is.null(col_order)) NULL else I(as.character(col_order)),
    margin_titles = mt
  )
  g
}

#' @rdname plt_grammar
#' @param by Facet wrap column name.
#' @param ncol Optional number of wrap columns.
#' @param scales Scale sharing mode (`"fixed"`, `"free"`, `"free_x"`, `"free_y"`).
#' @param order Optional explicit facet level order.
plt_facet_wrap <- function(g, by, ncol = NULL, scales = "fixed", order = NULL) {
  g <- assert_grammar(g)
  g$facet <- list(
    kind = "wrap",
    by = as.character(by),
    ncol = if (is.null(ncol)) NULL else as.integer(ncol),
    scales = tolower(as.character(scales)),
    order = if (is.null(order)) NULL else I(as.character(order))
  )
  g
}

#' @rdname plt_grammar
#' @param title,xlabel,ylabel Optional figure title and axis labels.
plt_grammar_labs <- function(g, title = NULL, xlabel = NULL, ylabel = NULL, color = NULL, shape = NULL) {
  g <- assert_grammar(g)
  if (!is.null(title)) g$labels$title <- as.character(title)
  if (!is.null(xlabel)) g$labels$xlabel <- as.character(xlabel)
  if (!is.null(ylabel)) g$labels$ylabel <- as.character(ylabel)
  if (!is.null(color)) g$labels$color <- as.character(color)
  if (!is.null(shape)) g$labels$shape <- as.character(shape)
  g
}

#' @rdname plt_grammar
#' @param name Theme name (e.g. `"publication"`, `"nature"`, `"dark"`).
#' @param grid Optional logical grid toggle.
#' @param dpi Optional DPI override.
#' @param legend_loc Optional legend location.
#' @param show_legend Optional logical legend visibility toggle.
#' @param abc Optional panel label style (e.g. `"(a)"`).
plt_grammar_theme <- function(
  g,
  name = NULL,
  grid = NULL,
  dpi = NULL,
  legend_loc = NULL,
  show_legend = NULL,
  abc = NULL
) {
  g <- assert_grammar(g)
  if (!is.null(name)) g$theme$name <- as.character(name)
  if (!is.null(grid)) g$theme$grid <- isTRUE(grid)
  if (!is.null(dpi)) g$theme$dpi <- as.numeric(dpi)
  if (!is.null(legend_loc)) g$theme$legend_loc <- as.character(legend_loc)
  if (!is.null(show_legend)) g$theme$show_legend <- isTRUE(show_legend)
  if (!is.null(abc)) g$theme$abc <- as.character(abc)
  g
}

grammar_to_spec_json <- function(g) {
  g <- assert_grammar(g)
  payload <- list(
    aes = g$aes,
    layers = I(g$layers),
    facet = g$facet,
    scales = g$scales,
    labels = g$labels,
    theme = g$theme
  )
  plotato_to_json(payload, auto_unbox = TRUE)
}

#' @rdname plt_grammar
plt_grammar_build <- function(g) {
  g <- assert_grammar(g)
  spec_json <- grammar_to_spec_json(g)
  ptr <- .Call(C_plotato_grammar_build_figure, spec_json, g$data)
  dpi <- if (!is.null(g$theme$dpi)) as.numeric(g$theme$dpi) else 150.0
  new_plotato_figure_obj(ptr, dpi = dpi)
}

#' @rdname plt_grammar
#' @param spec Either a `plotato_grammar` object or a raw JSON grammar specification string.
#' @param format Output format (`"svg"`, `"pdf"`, `"png"`, `"png_cpu"`, `"html"`, `"embed_html"`, `"json"`).
plt_render_grammar <- function(spec, data = NULL, format = "svg", dpi = 0.0) {
  if (inherits(spec, "plotato_grammar")) {
    spec_json <- grammar_to_spec_json(spec)
    if (is.null(data)) data <- spec$data
  } else {
    spec_json <- as.character(spec)
  }
  fmt <- tolower(as.character(format))
  as_raw <- fmt %in% c("pdf", "png", "png_cpu", "png-cpu")
  .Call(C_plotato_render_grammar_spec, spec_json, data, fmt, as.numeric(dpi), as_raw)
}

#' @rdname plt_grammar
#' @param ... Unused additional arguments.
print.plotato_grammar <- function(x, ...) {
  cat(
    sprintf(
      "<plotato_grammar: %d layer(s), facet=%s>\n",
      length(x$layers),
      if (!is.null(x$facet$kind)) x$facet$kind else "none"
    ),
    sep = ""
  )
  invisible(x)
}

# =========================================================================
# Streaming Telemetry Ring Buffers
# =========================================================================

#' High-Frequency Ring-Buffer Streaming Telemetry Plots
#'
#' Register fixed-capacity streaming channels on a `plotato_figure`, push scalar
#' or batch `(x, y)` telemetry samples, synchronize downsampled lines in-place,
#' and emit JSON `StreamDeltaBatch` payloads.
#'
#' @param fig A `plotato_figure` object.
#' @param ax 1-based subplot index (default `1L`).
#' @param capacity Fixed ring-buffer sample capacity (default `4096L`).
#' @param window Optional sliding x-window width (`NaN` disables windowing).
#' @param label Optional channel legend label.
#' @param color Optional line color string.
#' @param linewidth Line width in points (`0` for theme default).
#' @param downsample Downsampling method (`"minmax"` or `"lttb"`).
#' @param max_points Maximum rendered points per sync (`2048L` default).
#'
#' @return `plt_stream_line()` returns the numeric `stream_id`.
#'   `plt_stream_plot()` returns an S3 `"plotato_stream"` handle containing `fig` and `stream_id`.
#'   `plt_stream_push()`, `plt_stream_push_batch()`, and `plt_stream_clear()` return `fig` invisibly.
#'   `plt_stream_sync()` returns a logical indicating whether axis bounds changed.
#'   `plt_stream_delta_json()` returns a UTF-8 JSON character scalar.
plt_stream_line <- function(
  fig,
  ax = 1L,
  capacity = 4096L,
  window = NaN,
  label = NULL,
  color = NULL,
  linewidth = 0.0,
  downsample = "minmax",
  max_points = 2048L
) {
  .Call(
    C_plotato_add_stream_line,
    assert_figure(fig),
    resolve_ax(ax),
    as.integer(capacity),
    as.numeric(window),
    label,
    color,
    as.numeric(linewidth),
    downsample,
    as.integer(max_points)
  )
}

#' @rdname plt_stream_line
#' @param width,height Optional figure dimensions in inches for `plt_stream_plot()`.
#' @param dpi Figure DPI for `plt_stream_plot()`.
plt_stream_plot <- function(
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
) {
  if (is.null(fig)) {
    fig <- plotato_figure(1L, 1L, width = width, height = height, dpi = dpi)
  }
  sid <- plt_stream_line(
    fig,
    ax = ax,
    capacity = capacity,
    window = window,
    label = label,
    color = color,
    linewidth = linewidth,
    downsample = downsample,
    max_points = max_points
  )
  structure(
    list(fig = fig, stream_id = sid, ax = as.integer(ax)),
    class = "plotato_stream"
  )
}

#' @rdname plt_stream_line
#' @param stream_id Numeric stream ID returned by `plt_stream_line()` (or a `plotato_stream` handle).
#' @param x,y Scalar or numeric vector telemetry coordinates.
plt_stream_push <- function(fig, stream_id, x, y = NULL) {
  if (inherits(fig, "plotato_stream")) {
    if (is.null(y)) {
      y <- x
      x <- stream_id
    }
    stream_id <- fig$stream_id
    fig <- fig$fig
  }
  .Call(C_plotato_stream_push, assert_figure(fig), as.numeric(stream_id), as.numeric(x), as.numeric(y))
  invisible(fig)
}

#' @rdname plt_stream_line
plt_stream_push_batch <- function(fig, stream_id, x, y = NULL) {
  if (inherits(fig, "plotato_stream")) {
    if (is.null(y)) {
      y <- x
      x <- stream_id
    }
    stream_id <- fig$stream_id
    fig <- fig$fig
  }
  .Call(
    C_plotato_stream_push_batch,
    assert_figure(fig),
    as.numeric(stream_id),
    as.numeric(x),
    as.numeric(y)
  )
  invisible(fig)
}

#' @rdname plt_stream_line
plt_stream_clear <- function(fig, stream_id = NULL) {
  if (inherits(fig, "plotato_stream")) {
    stream_id <- fig$stream_id
    fig <- fig$fig
  }
  .Call(C_plotato_stream_clear, assert_figure(fig), as.numeric(stream_id))
  invisible(fig)
}

#' @rdname plt_stream_line
#' @param target_points Optional downsampling budget override (`0L` uses stream default).
plt_stream_sync <- function(fig, target_points = 0L) {
  if (inherits(fig, "plotato_stream")) {
    fig <- fig$fig
  }
  .Call(C_plotato_stream_sync, assert_figure(fig), as.integer(target_points))
}

#' @rdname plt_stream_line
plt_stream_delta_json <- function(fig, target_points = 0L) {
  if (inherits(fig, "plotato_stream")) {
    fig <- fig$fig
  }
  .Call(C_plotato_stream_frame_delta_json, assert_figure(fig), as.integer(target_points))
}
