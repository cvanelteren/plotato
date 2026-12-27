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

#' Initialize a Declarative Grammar of Graphics Specification
#'
#' Builds a declarative grammar specification over an R `data.frame` (or named
#' list of equal-length column vectors) compiled directly by Plotato's shared
#' pure-Rust `plotato-grammar` engine via zero-copy columnar FFI.
#'
#' @param data A `data.frame`, named list of equal-length column vectors, or `NULL`
#'   when passing an inline JSON spec directly to `plt_render_grammar()`.
#' @param x Optional column name mapped to horizontal position.
#' @param y Optional column name mapped to vertical position.
#' @param color Optional column name mapped to stroke/fill color grouping.
#' @param hue Alias for `color` when `color` is `NULL`.
#' @param size Optional column name mapped to marker size.
#' @param shape Optional column name mapped to marker glyph shape.
#' @param group Optional column name defining discrete line/ribbon groups.
#' @param ymin Optional lower bound column name for `plt_geom_ribbon()`.
#' @param ymax Optional upper bound column name for `plt_geom_ribbon()`.
#' @param label Optional column name providing text annotation labels.
#'
#' @return An S3 object of class `"plotato_grammar"`.
#' @examples
#' fig <- plt_grammar(iris, x = "Sepal.Length", y = "Petal.Length", color = "Species") |>
#'   plt_geom_point(size = 34, alpha = 0.85) |>
#'   plt_geom_smooth(method = "ols", se = TRUE) |>
#'   plt_grammar_labs(title = "Iris Petal Scaling", xlabel = "Sepal length (cm)", ylabel = "Petal length (cm)") |>
#'   plt_grammar_build()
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

#' Add a Scatter Point Layer to a Grammar Specification
#'
#' Appends a point geometry layer mapped to the grammar's `x` and `y` aesthetics.
#'
#' @param g A `plotato_grammar` object.
#' @param size Optional fixed marker area in `pt^2`.
#' @param marker Optional marker symbol (`"o"`, `"s"`, `"^"`, `"d"`).
#' @param alpha Optional opacity in `(0, 1]`.
#' @param color Optional fixed hex/CSS color overriding palette cycling.
#' @param label Optional explicit legend label.
#'
#' @return The updated `plotato_grammar` object.
#' @examples
#' df <- data.frame(temp = c(280, 300, 320, 340, 360), pressure = c(1.02, 1.15, 1.29, 1.44, 1.59))
#' fig <- plt_grammar(df, x = "temp", y = "pressure") |>
#'   plt_geom_point(size = 44, color = "#1b6ca8", alpha = 0.9) |>
#'   plt_grammar_labs(title = "Isochoric Gas Law", xlabel = "Temperature (K)", ylabel = "Pressure (atm)") |>
#'   plt_grammar_build()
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

#' Add a Connected Line Layer to a Grammar Specification
#'
#' Appends a line geometry layer connecting observations per color/group aesthetic.
#'
#' @param g A `plotato_grammar` object.
#' @param linewidth Optional line width in points.
#' @param linestyle Optional line style (`"solid"`, `"dashed"`, `"dotted"`).
#' @param marker Optional vertex marker symbol.
#' @param alpha Optional opacity in `(0, 1]`.
#' @param color Optional fixed line color string.
#' @param sort_x Logical; sort points by ascending x before connecting.
#' @param label Optional explicit legend label.
#'
#' @return The updated `plotato_grammar` object.
#' @examples
#' t_sec <- seq(0, 8, length.out = 50)
#' df <- data.frame(t = t_sec, y = exp(-0.35 * t_sec))
#' fig <- plt_grammar(df, x = "t", y = "y") |>
#'   plt_geom_line(linewidth = 1.8, color = "#2b5b84", sort_x = TRUE) |>
#'   plt_grammar_labs(title = "Exponential Relaxation", xlabel = "Time (s)", ylabel = "Signal (AU)") |>
#'   plt_grammar_build()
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

#' Add a Categorical or Grouped Bar Layer to a Grammar Specification
#'
#' Appends a bar geometry layer with `"identity"`, `"dodge"`, or `"stack"`
#' positioning across color groups.
#'
#' @param g A `plotato_grammar` object.
#' @param width Optional bar width in category units.
#' @param position Position adjustment (`"identity"`, `"dodge"`, or `"stack"`).
#' @param horizontal Logical; draw horizontal bars when `TRUE`.
#' @param alpha Optional fill opacity in `(0, 1]`.
#' @param color Optional fixed fill color string.
#' @param label Optional explicit legend label.
#'
#' @return The updated `plotato_grammar` object.
#' @examples
#' df <- data.frame(station = c("North", "South", "East", "West"), yield_t = c(4.2, 5.1, 3.8, 4.9))
#' fig <- plt_grammar(df, x = "station", y = "yield_t") |>
#'   plt_geom_bar(width = 0.6, color = "#1b9e77", alpha = 0.9) |>
#'   plt_grammar_labs(title = "Field Trial Yield", xlabel = "Station", ylabel = "Yield (t/ha)") |>
#'   plt_grammar_build()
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

#' Add a Filled Area Layer to a Grammar Specification
#'
#' Appends an area geometry layer shaded between `y` and zero (or stacked
#' across groups when `position = "stack"`).
#'
#' @param g A `plotato_grammar` object.
#' @param position Multi-group arrangement (`"identity"` or `"stack"`).
#' @param alpha Optional fill opacity in `(0, 1]`.
#' @param color Optional fixed fill color string.
#' @param outline Logical; draw upper boundary outline stroke when `TRUE`.
#' @param label Optional explicit legend label.
#'
#' @return The updated `plotato_grammar` object.
#' @examples
#' hrs <- seq(0, 22, by = 2)
#' df <- data.frame(hour = hrs, solar_mw = pmax(0, 120 * sin((hrs - 6) * pi / 12)))
#' fig <- plt_grammar(df, x = "hour", y = "solar_mw") |>
#'   plt_geom_area(alpha = 0.45, color = "#e69f00", outline = TRUE) |>
#'   plt_grammar_labs(title = "Diurnal Solar Generation", xlabel = "Hour", ylabel = "Power (MW)") |>
#'   plt_grammar_build()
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

#' Add a Confidence Ribbon Layer to a Grammar Specification
#'
#' Appends a shaded band between the grammar's `ymin` and `ymax` aesthetics
#' along `x`.
#'
#' @param g A `plotato_grammar` object.
#' @param alpha Optional band opacity in `(0, 1]`.
#' @param color Optional band fill color string.
#' @param edgecolor Optional boundary stroke color string.
#' @param label Optional explicit legend label.
#'
#' @return The updated `plotato_grammar` object.
#' @examples
#' t_day <- seq(0, 10, length.out = 40)
#' mu <- 2.0 * (1 - exp(-0.3 * t_day))
#' df <- data.frame(t = t_day, y = mu, lo = mu - 0.18, hi = mu + 0.18)
#' fig <- plt_grammar(df, x = "t", y = "y", ymin = "lo", ymax = "hi") |>
#'   plt_geom_ribbon(alpha = 0.25, color = "#1b6ca8") |>
#'   plt_geom_line(linewidth = 1.8, color = "#1b6ca8") |>
#'   plt_grammar_build()
plt_geom_ribbon <- function(g, alpha = NULL, color = NULL, edgecolor = NULL, label = NULL) {
  grammar_push_layer(g, list(
    geom = "ribbon",
    alpha = if (is.null(alpha)) NULL else as.numeric(alpha),
    color = color,
    edgecolor = edgecolor,
    label = label
  ))
}

#' Add a 1D Histogram Layer to a Grammar Specification
#'
#' Computes and appends a binned histogram over the grammar's `x` aesthetic.
#'
#' @param g A `plotato_grammar` object.
#' @param bins Integer bin count (`0L` for automatic binning).
#' @param density Logical; normalize histogram to probability density.
#' @param cumulative Logical; plot cumulative bin totals.
#' @param alpha Optional fill opacity in `(0, 1]`.
#' @param color Optional fixed fill color string.
#' @param label Optional explicit legend label.
#'
#' @return The updated `plotato_grammar` object.
#' @examples
#' idx <- seq_len(120)
#' df <- data.frame(energy = 10 + 1.8 * sin(0.7 * idx) + 0.6 * cos(1.9 * idx))
#' fig <- plt_grammar(df, x = "energy") |>
#'   plt_geom_hist(bins = 18L, density = TRUE, color = "#2b5b84", alpha = 0.8) |>
#'   plt_grammar_labs(title = "Detector Energy Resolution", xlabel = "Energy (MeV)", ylabel = "Density") |>
#'   plt_grammar_build()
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

#' Add a Boxplot Summary Layer to a Grammar Specification
#'
#' Appends quartile box-and-whisker summaries grouped by the `x` aesthetic.
#'
#' @param g A `plotato_grammar` object.
#' @param width Optional box width in category units.
#' @param show_fliers Logical; show outlier flier points beyond 1.5x IQR.
#' @param show_means Logical; overlay sample mean markers inside each box.
#' @param alpha Optional fill opacity in `(0, 1]`.
#' @param color Optional fixed box color string.
#' @param label Optional explicit legend label.
#'
#' @return The updated `plotato_grammar` object.
#' @examples
#' fig <- plt_grammar(iris, x = "Species", y = "Sepal.Width") |>
#'   plt_geom_box(show_means = TRUE, alpha = 0.78) |>
#'   plt_grammar_labs(title = "Iris Sepal Width by Species", xlabel = "Species", ylabel = "Sepal width (cm)") |>
#'   plt_grammar_build()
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

#' Add a Violin Density Layer to a Grammar Specification
#'
#' Appends mirrored kernel-density violin distributions grouped by `x`.
#'
#' @param g A `plotato_grammar` object.
#' @param width Optional maximum half-violin width in category units.
#' @param show_box Logical; draw an inner quartile box inside each violin.
#' @param show_median Logical; draw a median marker inside each violin.
#' @param alpha Optional fill opacity in `(0, 1]`.
#' @param color Optional fixed fill color string.
#' @param label Optional explicit legend label.
#'
#' @return The updated `plotato_grammar` object.
#' @examples
#' fig <- plt_grammar(iris, x = "Species", y = "Petal.Length") |>
#'   plt_geom_violin(show_box = TRUE, show_median = TRUE, alpha = 0.72) |>
#'   plt_grammar_labs(title = "Iris Petal Length Distribution", xlabel = "Species", ylabel = "Petal length (cm)") |>
#'   plt_grammar_build()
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

#' Add a Regression or LOESS Smoothing Layer to a Grammar Specification
#'
#' Fits an `"ols"`, `"loess"`, or `"rolling"` trend line per group with an
#' optional 95% confidence envelope.
#'
#' @param g A `plotato_grammar` object.
#' @param method Smoother method (`"ols"`, `"loess"`, or `"rolling"`).
#' @param span LOESS neighborhood smoothing span in `(0, 1]`.
#' @param window Rolling average window length in samples.
#' @param se Logical; shade the 95% confidence interval band when `TRUE`.
#' @param linewidth Optional fitted curve width in points.
#' @param alpha Optional confidence band opacity in `(0, 1]`.
#' @param color Optional fixed curve color string.
#' @param label Optional explicit legend label.
#'
#' @return The updated `plotato_grammar` object.
#' @examples
#' xs <- seq(0, 10, length.out = 36)
#' df <- data.frame(x = xs, y = 1.6 * xs + 2.5 * sin(0.6 * xs))
#' fig <- plt_grammar(df, x = "x", y = "y") |>
#'   plt_geom_point(size = 28) |>
#'   plt_geom_smooth(method = "loess", span = 0.65, se = TRUE, color = "#c0392b") |>
#'   plt_grammar_build()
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

#' Add a Horizontal Reference Line to a Grammar Specification
#'
#' Draws a horizontal guide line across every facet panel at `y = yintercept`.
#'
#' @param g A `plotato_grammar` object.
#' @param yintercept Horizontal reference line y-intercept.
#' @param color Optional line color string.
#' @param linewidth Optional line width in points.
#' @param linestyle Optional dash style (`"solid"`, `"dashed"`, `"dotted"`).
#' @param alpha Optional opacity in `(0, 1]`.
#' @param label Optional legend label.
#'
#' @return The updated `plotato_grammar` object.
#' @examples
#' df <- data.frame(day = seq_len(10), score = c(0.2, 0.5, 0.8, 1.3, 1.6, 1.4, 1.9, 2.2, 2.1, 2.5))
#' fig <- plt_grammar(df, x = "day", y = "score") |>
#'   plt_geom_line(color = "#1b6ca8") |>
#'   plt_geom_hline(1.5, color = "#c0392b", linestyle = "dashed", label = "Threshold") |>
#'   plt_grammar_build()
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

#' Add a Vertical Reference Line to a Grammar Specification
#'
#' Draws a vertical guide line across every facet panel at `x = xintercept`.
#'
#' @param g A `plotato_grammar` object.
#' @param xintercept Vertical reference line x-intercept.
#' @param color Optional line color string.
#' @param linewidth Optional line width in points.
#' @param linestyle Optional dash style (`"solid"`, `"dashed"`, `"dotted"`).
#' @param alpha Optional opacity in `(0, 1]`.
#' @param label Optional legend label.
#'
#' @return The updated `plotato_grammar` object.
#' @examples
#' df <- data.frame(t = 0:12, y = c(0.1, 0.1, 0.2, 0.2, 0.8, 1.5, 2.1, 2.4, 2.5, 2.5, 2.4, 2.4, 2.3))
#' fig <- plt_grammar(df, x = "t", y = "y") |>
#'   plt_geom_line(color = "#2b5b84") |>
#'   plt_geom_vline(4.0, color = "#d95f02", linestyle = "dashed", label = "Stimulus onset") |>
#'   plt_grammar_build()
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

#' Configure 2D Matrix Faceting (FacetGrid) on a Grammar Specification
#'
#' Splits observations into a 2D matrix of small-multiple panels indexed by
#' categorical `rows` and/or `cols` variables.
#'
#' @param g A `plotato_grammar` object.
#' @param rows Optional column name defining facet grid rows.
#' @param cols Optional column name defining facet grid columns.
#' @param share_x Logical; share x-axis scales across columns.
#' @param share_y Logical; share y-axis scales across rows.
#' @param row_order Optional explicit character ordering of row levels.
#' @param col_order Optional explicit character ordering of column levels.
#' @param margin_titles Optional logical toggle for outer margin strip titles.
#'
#' @return The updated `plotato_grammar` object.
#' @examples
#' df <- data.frame(
#'   wt = mtcars$wt, mpg = mtcars$mpg,
#'   cyl = paste0(mtcars$cyl, " cyl"),
#'   trans = ifelse(mtcars$am == 1, "Manual", "Auto")
#' )
#' fig <- plt_grammar(df, x = "wt", y = "mpg") |>
#'   plt_geom_point(size = 30) |>
#'   plt_facet_grid(rows = "trans", cols = "cyl") |>
#'   plt_grammar_build()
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

#' Configure 1D Wrapped Faceting on a Grammar Specification
#'
#' Wraps panels partitioned by a single categorical column `by` into a balanced
#' multi-column layout.
#'
#' @param g A `plotato_grammar` object.
#' @param by Column name partitioning observations into facet panels.
#' @param ncol Optional maximum number of wrap columns.
#' @param scales Axis scale sharing mode (`"fixed"`, `"free"`, `"free_x"`, `"free_y"`).
#' @param order Optional explicit character ordering of facet levels.
#'
#' @return The updated `plotato_grammar` object.
#' @examples
#' fig <- plt_grammar(iris, x = "Sepal.Length", y = "Petal.Length", color = "Species") |>
#'   plt_geom_point(size = 30) |>
#'   plt_geom_smooth(method = "ols", se = TRUE) |>
#'   plt_facet_wrap("Species", ncol = 3L, scales = "fixed") |>
#'   plt_grammar_build()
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

#' Set Titles, Axis Labels, and Legend Headings on a Grammar Specification
#'
#' Updates human-readable titles and aesthetic legend headings on `g`.
#'
#' @param g A `plotato_grammar` object.
#' @param title Optional figure or panel title.
#' @param xlabel Optional horizontal axis label.
#' @param ylabel Optional vertical axis label.
#' @param color Optional legend title for the `color` aesthetic.
#' @param shape Optional legend title for the `shape` aesthetic.
#'
#' @return The updated `plotato_grammar` object.
#' @examples
#' fig <- plt_grammar(iris, x = "Sepal.Length", y = "Petal.Width", color = "Species") |>
#'   plt_geom_point(size = 32) |>
#'   plt_grammar_labs(
#'     title = "Floral Morphology",
#'     xlabel = "Sepal length (cm)",
#'     ylabel = "Petal width (cm)",
#'     color = "Iris species"
#'   ) |>
#'   plt_grammar_build()
plt_grammar_labs <- function(g, title = NULL, xlabel = NULL, ylabel = NULL, color = NULL, shape = NULL) {
  g <- assert_grammar(g)
  if (!is.null(title)) g$labels$title <- as.character(title)
  if (!is.null(xlabel)) g$labels$xlabel <- as.character(xlabel)
  if (!is.null(ylabel)) g$labels$ylabel <- as.character(ylabel)
  if (!is.null(color)) g$labels$color <- as.character(color)
  if (!is.null(shape)) g$labels$shape <- as.character(shape)
  g
}

#' Configure Theme, Gridlines, DPI, and Panel Lettering on a Grammar Specification
#'
#' Sets figure-level visual styling options applied when compiling `g`.
#'
#' @param g A `plotato_grammar` object.
#' @param name Built-in theme name (e.g. `"publication"`, `"nature"`, `"dark"`).
#' @param grid Optional logical gridline toggle.
#' @param dpi Optional raster DPI override.
#' @param legend_loc Optional legend placement string (e.g. `"upper right"`, `"outer right"`).
#' @param show_legend Optional logical legend visibility toggle.
#' @param abc Optional panel label style for faceted plots (e.g. `"(a)"`, `"A"`).
#'
#' @return The updated `plotato_grammar` object.
#' @examples
#' fig <- plt_grammar(iris, x = "Sepal.Length", y = "Petal.Length", color = "Species") |>
#'   plt_geom_point(size = 30) |>
#'   plt_facet_wrap("Species", ncol = 3L) |>
#'   plt_grammar_theme(name = "publication", grid = TRUE, dpi = 200, abc = "(a)") |>
#'   plt_grammar_build()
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

#' Compile a Grammar Specification into a Plotato Figure
#'
#' Compiles a `plotato_grammar` object and its columnar data through Plotato's
#' shared Rust `plotato-grammar` engine and returns an editable `plotato_figure`.
#'
#' @param g A `plotato_grammar` object with at least one layer.
#'
#' @return A compiled `plotato_figure` S3 object.
#' @examples
#' fig <- plt_grammar(iris, x = "Sepal.Length", y = "Petal.Length", color = "Species") |>
#'   plt_geom_point() |>
#'   plt_geom_smooth(method = "ols", se = TRUE) |>
#'   plt_grammar_build()
#' svg_out <- plt_to_svg(fig)
plt_grammar_build <- function(g) {
  g <- assert_grammar(g)
  spec_json <- grammar_to_spec_json(g)
  ptr <- .Call(C_plotato_grammar_build_figure, spec_json, g$data)
  dpi <- if (!is.null(g$theme$dpi)) as.numeric(g$theme$dpi) else 150.0
  new_plotato_figure_obj(ptr, dpi = dpi)
}

#' Compile and Render a Grammar Specification Directly to Output Bytes
#'
#' Compiles a `plotato_grammar` object (or portable JSON grammar spec string)
#' together with optional tabular `data` directly to SVG, PDF, PNG, HTML, or JSON.
#'
#' @param spec Either a `plotato_grammar` object or a raw JSON grammar specification string.
#' @param data Optional `data.frame` or named list providing columns referenced in `spec`.
#' @param format Output format (`"svg"`, `"pdf"`, `"png"`, `"png_cpu"`, `"html"`, `"embed_html"`, `"json"`).
#' @param dpi Raster resolution in DPI for PNG formats (`0` uses spec/default DPI).
#'
#' @return UTF-8 character scalar for text formats (`"svg"`, `"html"`, `"json"`) or raw vector for binary formats.
#' @examples
#' g <- plt_grammar(iris, x = "Sepal.Length", y = "Petal.Length", color = "Species") |>
#'   plt_geom_point(size = 30) |>
#'   plt_grammar_labs(title = "Direct Grammar Export", xlabel = "Sepal length (cm)", ylabel = "Petal length (cm)")
#' svg_text <- plt_render_grammar(g, format = "svg")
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

#' Print Summary of a Plotato Grammar Specification
#'
#' Displays the number of attached geometry layers and active faceting mode of
#' a `plotato_grammar` object.
#'
#' @param x A `plotato_grammar` object.
#' @param ... Unused additional arguments.
#'
#' @return `x`, invisibly.
#' @examples
#' g <- plt_grammar(iris, x = "Sepal.Length", y = "Petal.Length", color = "Species") |>
#'   plt_geom_point() |>
#'   plt_facet_wrap("Species", ncol = 3L)
#' print(g)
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

#' Register a Fixed-Capacity Streaming Line Channel on a Figure
#'
#' Allocates a ring-buffer telemetry channel on subplot `ax` with configurable
#' sliding window and `"minmax"` / `"lttb"` downsampling, returning its
#' `stream_id`.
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
#' @return Numeric `stream_id` handle used by `plt_stream_push()` and `plt_stream_push_batch()`.
#' @examples
#' fig <- plotato_figure(width = 6.2, height = 3.4)
#' sid <- plt_stream_line(fig, capacity = 2048L, window = 10.0, label = "ECG Lead II", color = "#1b6ca8")
#' t_sec <- seq(0, 4, length.out = 200)
#' ecg <- sin(2 * pi * 1.2 * t_sec) + 0.25 * sin(2 * pi * 6 * t_sec)
#' plt_stream_push_batch(fig, sid, t_sec, ecg)
#' plt_stream_sync(fig)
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

#' Create a Pipe-Friendly Streaming Telemetry Plot Handle
#'
#' Convenience constructor allocating a figure (when `fig` is `NULL`) and
#' registering a ring-buffer streaming channel wrapped in a `"plotato_stream"`
#' handle.
#'
#' @param fig Optional existing `plotato_figure` object (`NULL` creates a new `1 x 1` figure).
#' @param ax 1-based subplot index (default `1L`).
#' @param capacity Fixed ring-buffer sample capacity (default `4096L`).
#' @param window Optional sliding x-window width (`NaN` disables windowing).
#' @param label Optional channel legend label.
#' @param color Optional line color string.
#' @param linewidth Line width in points (`0` for theme default).
#' @param downsample Downsampling method (`"minmax"` or `"lttb"`).
#' @param max_points Maximum rendered points per sync (`2048L` default).
#' @param width Optional figure width in inches when `fig` is `NULL`.
#' @param height Optional figure height in inches when `fig` is `NULL`.
#' @param dpi Figure DPI when `fig` is `NULL` (default `150`).
#'
#' @return An S3 `"plotato_stream"` object containing `fig`, `stream_id`, and `ax`.
#' @examples
#' sp <- plt_stream_plot(capacity = 2048L, window = 8.0, label = "IMU Z", color = "#2b5b84", width = 6.0, height = 3.2)
#' ts <- seq(0, 6, length.out = 240)
#' accel <- 9.81 + 0.35 * sin(2 * pi * 3 * ts)
#' plt_stream_push_batch(sp, ts, accel)
#' plt_stream_sync(sp)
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

#' Push a Single Telemetry Sample into a Stream Ring Buffer
#'
#' Appends one `(x, y)` sample into `stream_id` with zero heap allocation.
#' Accepts either `(fig, stream_id, x, y)` or `(stream_handle, x, y)`.
#'
#' @param fig A `plotato_figure` or `plotato_stream` object.
#' @param stream_id Numeric stream ID from `plt_stream_line()` (or `x` when `fig` is a `plotato_stream`).
#' @param x Numeric x coordinate (or `y` when `fig` is a `plotato_stream`).
#' @param y Optional numeric y measurement.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' sp <- plt_stream_plot(capacity = 1024L, label = "Sensor 1", color = "#d95f02")
#' for (k in seq_len(50)) {
#'   t_val <- 0.05 * k
#'   plt_stream_push(sp, t_val, sin(2.5 * t_val) * exp(-0.1 * t_val))
#' }
#' plt_stream_sync(sp)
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

#' Push a Contiguous Batch of Samples into a Stream Ring Buffer
#'
#' Appends vectors `(x, y)` into `stream_id` in a single FFI call. Accepts
#' either `(fig, stream_id, x, y)` or `(stream_handle, x, y)`.
#'
#' @param fig A `plotato_figure` or `plotato_stream` object.
#' @param stream_id Numeric stream ID from `plt_stream_line()` (or `x` vector when `fig` is a `plotato_stream`).
#' @param x Numeric vector of x coordinates (or `y` vector when `fig` is a `plotato_stream`).
#' @param y Optional numeric vector of y measurements matching `length(x)`.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' sp <- plt_stream_plot(capacity = 4096L, window = 5.0, label = "Accelerometer", color = "#1b6ca8")
#' ts <- seq(0, 5, length.out = 250)
#' vals <- 9.81 + 0.4 * sin(2 * pi * 4 * ts)
#' plt_stream_push_batch(sp, ts, vals)
#' plt_stream_sync(sp)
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

#' Clear Buffered Samples in a Streaming Channel
#'
#' Resets buffered telemetry samples for `stream_id` to empty while keeping
#' the ring-buffer allocation and line styling intact.
#'
#' @param fig A `plotato_figure` or `plotato_stream` object.
#' @param stream_id Optional numeric stream ID (inferred automatically when `fig` is a `plotato_stream`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' sp <- plt_stream_plot(capacity = 1024L, label = "Pressure (kPa)", color = "#1b9e77")
#' plt_stream_push_batch(sp, seq(0, 5, length.out = 60), 101.3 + 0.2 * sin(seq(0, 5, length.out = 60)))
#' plt_stream_clear(sp)
#' plt_stream_push_batch(sp, seq(0, 2, length.out = 30), 100.8 + 0.1 * cos(seq(0, 2, length.out = 30)))
#' plt_stream_sync(sp)
plt_stream_clear <- function(fig, stream_id = NULL) {
  if (inherits(fig, "plotato_stream")) {
    stream_id <- fig$stream_id
    fig <- fig$fig
  }
  .Call(C_plotato_stream_clear, assert_figure(fig), as.numeric(stream_id))
  invisible(fig)
}

#' Synchronize Dirty Streaming Channels into Figure Geometry
#'
#' Flushes pending ring-buffer samples into the figure's plotted line geometry
#' using each stream's configured downsampling kernel.
#'
#' @param fig A `plotato_figure` or `plotato_stream` object.
#' @param target_points Optional downsampling vertex budget override (`0L` uses stream default).
#'
#' @return Logical scalar indicating whether axis layout bounds changed.
#' @examples
#' sp <- plt_stream_plot(capacity = 2048L, label = "Motor Torque", color = "#7570b3")
#' ts <- seq(0, 8, length.out = 160)
#' plt_stream_push_batch(sp, ts, 12.0 + 2.5 * sin(1.5 * ts))
#' bounds_changed <- plt_stream_sync(sp, target_points = 512L)
plt_stream_sync <- function(fig, target_points = 0L) {
  if (inherits(fig, "plotato_stream")) {
    fig <- fig$fig
  }
  .Call(C_plotato_stream_sync, assert_figure(fig), as.integer(target_points))
}

#' Sync Streams and Emit Incremental JSON StreamDeltaBatch
#'
#' Flushes dirty streaming channels and serializes an incremental JSON
#' `StreamDeltaBatch` frame payload suitable for WebSocket or HTML live viewers.
#'
#' @param fig A `plotato_figure` or `plotato_stream` object.
#' @param target_points Optional downsampling vertex budget override (`0L` uses stream default).
#'
#' @return UTF-8 JSON character scalar describing the incremental frame delta.
#' @examples
#' sp <- plt_stream_plot(capacity = 2048L, label = "Laser Power (mW)", color = "#c0392b")
#' ts <- seq(0, 2, length.out = 80)
#' plt_stream_push_batch(sp, ts, 4.5 + 0.08 * sin(8 * ts))
#' delta_json <- plt_stream_delta_json(sp, target_points = 256L)
plt_stream_delta_json <- function(fig, target_points = 0L) {
  if (inherits(fig, "plotato_stream")) {
    fig <- fig$fig
  }
  .Call(C_plotato_stream_frame_delta_json, assert_figure(fig), as.integer(target_points))
}
