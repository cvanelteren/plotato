# Internal helper: flatten a list of numeric sample groups (or single numeric vector)
flatten_sample_groups <- function(groups, labels = NULL) {
  if (is.numeric(groups) && !is.list(groups)) {
    groups <- list(groups)
  }
  if (!is.list(groups) || length(groups) == 0L) {
    stop("`groups` must be a non-empty list of numeric vectors.", call. = FALSE)
  }
  vecs <- lapply(groups, as.numeric)
  lens <- vapply(vecs, length, integer(1L))
  vals <- if (sum(lens) > 0L) unlist(vecs, use.names = FALSE) else numeric(0L)
  if (is.null(labels)) {
    nms <- names(groups)
    if (!is.null(nms)) {
      labels <- as.character(nms)
    }
  } else {
    labels <- as.character(labels)
  }
  list(values = as.numeric(vals), lens = as.numeric(lens), labels = labels)
}

# Internal helper: flatten single-hue or multi-hue grouped boxplot/violin inputs
flatten_hue_category_groups <- function(groups, category_labels = NULL, hue_labels = NULL) {
  if (is.numeric(groups) && !is.list(groups)) {
    groups <- list(groups)
  }
  if (!is.list(groups) || length(groups) == 0L) {
    stop("`groups` must be a non-empty list of numeric vectors or nested list of hue groups.", call. = FALSE)
  }
  is_nested <- is.list(groups[[1L]])
  if (!is_nested) {
    # Single-hue: list of categories
    n_cats <- length(groups)
    n_hues <- 1L
    cats <- if (!is.null(category_labels)) {
      as.character(category_labels)
    } else if (!is.null(names(groups))) {
      as.character(names(groups))
    } else {
      NULL
    }
    hues <- if (!is.null(hue_labels)) as.character(hue_labels) else NULL
    vecs <- lapply(groups, as.numeric)
    lens <- vapply(vecs, length, integer(1L))
    vals <- if (sum(lens) > 0L) unlist(vecs, use.names = FALSE) else numeric(0L)
    return(list(
      n_cats = n_cats,
      n_hues = n_hues,
      cats = cats,
      hues = hues,
      values = as.numeric(vals),
      lens = as.numeric(lens)
    ))
  }
  # Multi-hue: outer list = hues, inner list = categories
  n_hues <- length(groups)
  n_cats <- length(groups[[1L]])
  if (n_cats == 0L || any(vapply(groups, length, integer(1L)) != n_cats)) {
    stop("All hue groups must have the same number of non-empty categories.", call. = FALSE)
  }
  hues <- if (!is.null(hue_labels)) {
    as.character(hue_labels)
  } else if (!is.null(names(groups))) {
    as.character(names(groups))
  } else {
    NULL
  }
  cats <- if (!is.null(category_labels)) {
    as.character(category_labels)
  } else if (!is.null(names(groups[[1L]]))) {
    as.character(names(groups[[1L]]))
  } else {
    NULL
  }
  cells <- unlist(groups, recursive = FALSE, use.names = FALSE)
  vecs <- lapply(cells, as.numeric)
  lens <- vapply(vecs, length, integer(1L))
  vals <- if (sum(lens) > 0L) unlist(vecs, use.names = FALSE) else numeric(0L)
  list(
    n_cats = n_cats,
    n_hues = n_hues,
    cats = cats,
    hues = hues,
    values = as.numeric(vals),
    lens = as.numeric(lens)
  )
}

#' Distribution, Statistical, Flow, and Multivariate Plots
#'
#' Pipe-friendly wrappers for beeswarm, boxplot, violin, raincloud, ridgeline,
#' treemap, Sankey, curved quiver / streamplot, hexbin, Q-Q, Bland-Altman,
#' chord, parallel coordinates, radar, hypothesis tests, statistical brackets,
#' hierarchical clustering, datashader, and dynamical-system plots.
#'
#' @param fig A `plotato_figure` object.
#' @param groups Named or unnamed list of numeric sample vectors (or for
#'   `plt_boxplot()` / `plt_violin()`, a nested list of hues containing category vectors).
#' @param ax 1-based subplot index (default `1L`).
#' @param labels Optional character vector of group labels.
#' @param max_width Maximum swarm width (`0` for default `0.72`).
#' @param marker_size Marker area in `pt^2` (`0` for default).
#' @param horizontal Logical; draw horizontally when `TRUE`.
#'
#' @return The modified `plotato_figure`, invisibly.
plt_beeswarm <- function(
  fig,
  groups,
  ax = 1L,
  labels = NULL,
  max_width = 0.0,
  marker_size = 0.0,
  horizontal = FALSE
) {
  flat <- flatten_sample_groups(groups, labels)
  .Call(
    C_plotato_add_beeswarm,
    assert_figure(fig),
    resolve_ax(ax),
    flat$values,
    flat$lens,
    flat$labels,
    as.numeric(max_width),
    as.numeric(marker_size),
    isTRUE(horizontal)
  )
  invisible(fig)
}

#' @rdname plt_beeswarm
#' @param category_labels Optional character vector of category tick labels.
#' @param hue_labels Optional character vector of hue legend labels.
#' @param group_width Dodged group width (`0` for default).
plt_boxplot <- function(
  fig,
  groups,
  ax = 1L,
  category_labels = NULL,
  hue_labels = NULL,
  group_width = 0.0,
  horizontal = FALSE
) {
  flat <- flatten_hue_category_groups(groups, category_labels, hue_labels)
  .Call(
    C_plotato_add_grouped_boxplot,
    assert_figure(fig),
    resolve_ax(ax),
    flat$cats,
    as.integer(flat$n_cats),
    flat$hues,
    as.integer(flat$n_hues),
    flat$values,
    flat$lens,
    as.numeric(group_width),
    isTRUE(horizontal)
  )
  invisible(fig)
}

#' @rdname plt_beeswarm
plt_violin <- function(
  fig,
  groups,
  ax = 1L,
  category_labels = NULL,
  hue_labels = NULL,
  group_width = 0.0,
  horizontal = FALSE
) {
  flat <- flatten_hue_category_groups(groups, category_labels, hue_labels)
  .Call(
    C_plotato_add_grouped_violin,
    assert_figure(fig),
    resolve_ax(ax),
    flat$cats,
    as.integer(flat$n_cats),
    flat$hues,
    as.integer(flat$n_hues),
    flat$values,
    flat$lens,
    as.numeric(group_width),
    isTRUE(horizontal)
  )
  invisible(fig)
}

#' @rdname plt_beeswarm
#' @param width Cloud width (`0` for default `0.38`).
#' @param show_box Logical; draw quartile box overlay.
#' @param show_means Logical; draw group means.
#' @param show_rain Logical; draw beeswarm rain points.
plt_raincloud <- function(
  fig,
  groups,
  ax = 1L,
  labels = NULL,
  horizontal = FALSE,
  width = 0.0,
  show_box = TRUE,
  show_means = TRUE,
  show_rain = TRUE
) {
  flat <- flatten_sample_groups(groups, labels)
  .Call(
    C_plotato_add_raincloud,
    assert_figure(fig),
    resolve_ax(ax),
    flat$values,
    flat$lens,
    flat$labels,
    isTRUE(horizontal),
    as.numeric(width),
    isTRUE(show_box),
    isTRUE(show_means),
    isTRUE(show_rain)
  )
  invisible(fig)
}

#' @rdname plt_beeswarm
#' @param overlap Vertical ridge overlap ratio (`0` for default `1.5`).
#' @param bandwidth KDE bandwidth (`0` for Silverman auto-bandwidth).
#' @param show_medians Logical; draw vertical median ticks.
#' @param cmap Optional colormap name.
plt_ridgeline <- function(
  fig,
  groups,
  ax = 1L,
  labels = NULL,
  overlap = 0.0,
  bandwidth = 0.0,
  show_medians = TRUE,
  cmap = NULL
) {
  flat <- flatten_sample_groups(groups, labels)
  .Call(
    C_plotato_add_ridgeline,
    assert_figure(fig),
    resolve_ax(ax),
    flat$values,
    flat$lens,
    flat$labels,
    as.numeric(overlap),
    as.numeric(bandwidth),
    isTRUE(show_medians),
    cmap
  )
  invisible(fig)
}

#' @rdname plt_beeswarm
#' @param values Numeric vector of positive item values (or flow weights).
#' @param pad Inter-tile padding (`-1` for default `0.015`).
#' @param show_values Logical; display numeric values on tiles/nodes.
plt_treemap <- function(fig, values, labels = NULL, ax = 1L, pad = -1.0, show_values = TRUE) {
  if (is.null(labels) && !is.null(names(values))) {
    labels <- names(values)
  }
  .Call(
    C_plotato_add_treemap,
    assert_figure(fig),
    resolve_ax(ax),
    if (is.null(labels)) NULL else as.character(labels),
    as.numeric(values),
    as.numeric(pad),
    isTRUE(show_values)
  )
  invisible(fig)
}

#' @rdname plt_beeswarm
#' @param sources Character vector of edge source node names.
#' @param targets Character vector of edge target node names.
#' @param node_width Node rectangle width (`0` for default `0.035`).
#' @param node_pad Vertical padding between nodes (`-1` for default `0.04`).
#' @param flow_alpha Flow ribbon opacity (`0` for default `0.72`).
plt_sankey <- function(
  fig,
  sources,
  targets,
  values,
  ax = 1L,
  node_width = 0.0,
  node_pad = -1.0,
  flow_alpha = 0.0,
  show_values = TRUE
) {
  .Call(
    C_plotato_add_sankey,
    assert_figure(fig),
    resolve_ax(ax),
    as.character(sources),
    as.character(targets),
    as.numeric(values),
    as.numeric(node_width),
    as.numeric(node_pad),
    as.numeric(flow_alpha),
    isTRUE(show_values)
  )
  invisible(fig)
}

#' @rdname plt_beeswarm
#' @param x Numeric vector of x grid coordinates (or x point coordinates).
#' @param y Numeric vector of y grid coordinates (or y point coordinates).
#' @param u,v Numeric 2D matrices (`length(y) x length(x)`) of vector field components.
#' @param density Streamline seed density (`0` for default `1.2`).
plt_quiver <- function(fig, x, y, u, v, ax = 1L, density = 0.0, cmap = NULL) {
  if (!is.matrix(u)) u <- as.matrix(u)
  if (!is.matrix(v)) v <- as.matrix(v)
  .Call(
    C_plotato_add_curved_quiver,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(x),
    as.numeric(y),
    as.numeric(t(u)),
    as.numeric(t(v)),
    as.numeric(density),
    cmap
  )
  invisible(fig)
}

#' @rdname plt_beeswarm
plt_streamplot <- function(fig, x, y, u, v, ax = 1L, density = 1.5, cmap = NULL) {
  plt_quiver(fig, x = x, y = y, u = u, v = v, ax = ax, density = density, cmap = cmap)
}

#' @rdname plt_beeswarm
#' @param samples Numeric vector of sample observations.
#' @param show_ci Logical; draw pointwise confidence envelope.
#' @param ci_level Confidence level in `(0, 1)` (`0` for default `0.95`).
plt_qqplot <- function(fig, samples, ax = 1L, show_ci = TRUE, ci_level = 0.95) {
  .Call(
    C_plotato_add_qqplot,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(samples),
    isTRUE(show_ci),
    as.numeric(ci_level)
  )
  invisible(fig)
}

#' @rdname plt_beeswarm
#' @param m1,m2 Paired numeric measurement vectors of equal length.
#' @param loa_sd Limits-of-agreement multiplier (`0` for default `1.96`).
#' @param show_band Logical; shade limits-of-agreement band.
plt_bland_altman <- function(fig, m1, m2, ax = 1L, loa_sd = 1.96, show_band = TRUE) {
  .Call(
    C_plotato_add_bland_altman,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(m1),
    as.numeric(m2),
    as.numeric(loa_sd),
    isTRUE(show_band)
  )
  invisible(fig)
}

#' @rdname plt_beeswarm
#' @param mat Square numeric `n x n` flow matrix (or numeric matrix for dendrogram/cluster/radar).
#' @param gap_deg Angular gap in degrees between chord arcs (`-1` for default `1.2`).
#' @param alpha Opacity in `(0, 1]`.
plt_chord <- function(fig, mat, labels = NULL, ax = 1L, gap_deg = -1.0, alpha = 0.0) {
  if (!is.matrix(mat)) mat <- as.matrix(mat)
  if (nrow(mat) != ncol(mat)) {
    stop("`mat` must be a square numeric matrix.", call. = FALSE)
  }
  if (is.null(labels) && !is.null(rownames(mat))) {
    labels <- rownames(mat)
  }
  .Call(
    C_plotato_add_chord,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(t(mat)),
    as.integer(nrow(mat)),
    if (is.null(labels)) NULL else as.character(labels),
    as.numeric(gap_deg),
    as.numeric(alpha)
  )
  invisible(fig)
}

#' @rdname plt_beeswarm
#' @param data Numeric matrix or data.frame (`n_rows x n_cols`).
#' @param columns Optional character vector of column names (defaults to `colnames(data)`).
#' @param group_ids Optional 1-based integer group IDs per row (or factor/character grouping vector).
#' @param group_labels Optional character vector of legend group labels.
#' @param normalize Logical; normalize each column to `[0, 1]`.
#' @param curved Logical; draw smooth Catmull-Rom curves.
plt_parallel_coords <- function(
  fig,
  data,
  ax = 1L,
  columns = NULL,
  group_ids = NULL,
  group_labels = NULL,
  normalize = TRUE,
  curved = FALSE
) {
  mat <- as.matrix(data)
  if (is.null(columns)) {
    columns <- colnames(mat)
    if (is.null(columns)) {
      columns <- paste0("V", seq_len(ncol(mat)))
    }
  }
  gids0 <- NULL
  if (!is.null(group_ids)) {
    if (is.character(group_ids) || is.factor(group_ids)) {
      f <- as.factor(group_ids)
      if (is.null(group_labels)) group_labels <- levels(f)
      gids0 <- as.numeric(as.integer(f) - 1L)
    } else {
      gids0 <- as.numeric(as.integer(group_ids) - 1L)
    }
  }
  .Call(
    C_plotato_add_parallel_coords,
    assert_figure(fig),
    resolve_ax(ax),
    as.character(columns),
    as.numeric(t(mat)),
    as.integer(nrow(mat)),
    gids0,
    if (is.null(group_labels)) NULL else as.character(group_labels),
    isTRUE(normalize),
    isTRUE(curved)
  )
  invisible(fig)
}

#' @rdname plt_beeswarm
#' @param axes_labels Optional character vector of spoke labels (length `ncol(mat)`).
#' @param series_labels Optional character vector of series legend labels (length `nrow(mat)`).
#' @param n_rings Number of concentric grid rings (`0L` for default `4L`).
#' @param circular Logical; draw circular rings instead of polygons.
#' @param fill_alpha Polygon fill opacity (`-1` for default `0.24`, `0` for outline-only).
plt_radar <- function(
  fig,
  mat,
  axes_labels = NULL,
  series_labels = NULL,
  ax = 1L,
  n_rings = 0L,
  circular = FALSE,
  fill_alpha = -1.0
) {
  if (!is.matrix(mat)) mat <- as.matrix(mat)
  if (is.null(axes_labels) && !is.null(colnames(mat))) axes_labels <- colnames(mat)
  if (is.null(series_labels) && !is.null(rownames(mat))) series_labels <- rownames(mat)
  .Call(
    C_plotato_add_radar,
    assert_figure(fig),
    resolve_ax(ax),
    if (is.null(axes_labels)) NULL else as.character(axes_labels),
    as.integer(ncol(mat)),
    if (is.null(series_labels)) NULL else as.character(series_labels),
    as.numeric(t(mat)),
    as.integer(nrow(mat)),
    as.integer(n_rings),
    isTRUE(circular),
    as.numeric(fill_alpha)
  )
  invisible(fig)
}

#' @rdname plt_beeswarm
#' @param a,b Numeric sample vectors for two-sample tests.
plt_welch_ttest <- function(a, b) {
  .Call(C_plotato_welch_ttest_pvalue, as.numeric(a), as.numeric(b))
}

#' @rdname plt_beeswarm
plt_mann_whitney_u <- function(a, b) {
  .Call(C_plotato_mann_whitney_u_pvalue, as.numeric(a), as.numeric(b))
}

#' @rdname plt_beeswarm
#' @param x1,x2 Bracket x-axis endpoints.
#' @param y Optional bracket y-height (`NaN` for auto-stacking).
#' @param label Optional custom bracket text.
#' @param pvalue Optional p-value formatted automatically when `label` is `NULL`.
plt_stat_bracket <- function(fig, x1, x2, ax = 1L, y = NaN, label = NULL, pvalue = NaN) {
  .Call(
    C_plotato_add_stat_bracket,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(x1),
    as.numeric(x2),
    as.numeric(y),
    label,
    as.numeric(pvalue)
  )
  invisible(fig)
}

#' @rdname plt_beeswarm
#' @param metric Distance metric (`"euclidean"`, `"correlation"`, `"cosine"`, `"manhattan"`).
#' @param method Linkage method (`"average"`, `"single"`, `"complete"`, `"ward"`).
plt_cluster_order <- function(mat, metric = "euclidean", method = "average") {
  if (!is.matrix(mat)) mat <- as.matrix(mat)
  .Call(
    C_plotato_hierarchical_cluster_order,
    as.numeric(t(mat)),
    as.integer(nrow(mat)),
    as.integer(ncol(mat)),
    metric,
    method
  )
}

#' @rdname plt_beeswarm
#' @param orientation Dendrogram orientation (`"top"`, `"bottom"`, `"left"`, `"right"`).
#' @param color Optional line/marker color string.
#' @param linewidth Optional line width in points (`0` for default).
plt_dendrogram <- function(
  fig,
  mat,
  ax = 1L,
  metric = "euclidean",
  method = "average",
  orientation = "top",
  color = NULL,
  linewidth = 0.0
) {
  if (!is.matrix(mat)) mat <- as.matrix(mat)
  order_idx <- .Call(
    C_plotato_add_dendrogram,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(t(mat)),
    as.integer(nrow(mat)),
    as.integer(ncol(mat)),
    metric,
    method,
    orientation,
    color,
    as.numeric(linewidth)
  )
  attr(fig, "dendrogram_order") <- order_idx
  invisible(fig)
}

#' Datashader Out-of-Core Rasterization & Hexbin Aggregation
#'
#' @param fig A `plotato_figure` object.
#' @param x,y Numeric coordinate vectors.
#' @param ax 1-based subplot index (default `1L`).
#' @param values Optional numeric value vector for reduction (`mean`, `sum`, `min`, `max`).
#' @param nx,ny Raster grid resolution (`0L` for default `600 x 400`).
#' @param agg Aggregation reducer (`"count"`, `"sum"`, `"mean"`, `"min"`, `"max"`, `"any"`).
#' @param how Transfer function (`"eq_hist"`, `"log"`, `"cbrt"`, `"linear"`).
#' @param cmap Optional colormap name (default `"Viridis"`).
#' @param spread_px Pixel spreading radius (`0L` for none).
#' @param dynspread Logical; enable adaptive dynamic spreading.
#' @param alpha Layer opacity in `(0, 1]`.
#'
#' @return The modified `plotato_figure`, invisibly.
plt_datashade <- function(
  fig,
  x,
  y,
  ax = 1L,
  values = NULL,
  nx = 0L,
  ny = 0L,
  agg = NULL,
  how = NULL,
  cmap = NULL,
  spread_px = 0L,
  dynspread = FALSE,
  alpha = 1.0
) {
  .Call(
    C_plotato_add_datashade_points,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(x),
    as.numeric(y),
    if (is.null(values)) NULL else as.numeric(values),
    as.integer(nx),
    as.integer(ny),
    agg,
    how,
    cmap,
    as.integer(spread_px),
    isTRUE(dynspread),
    as.numeric(alpha)
  )
  invisible(fig)
}

#' @rdname plt_datashade
plt_datashade_lines <- function(
  fig,
  x,
  y,
  ax = 1L,
  values = NULL,
  nx = 0L,
  ny = 0L,
  agg = NULL,
  how = NULL,
  cmap = NULL,
  spread_px = 0L,
  dynspread = FALSE,
  alpha = 1.0
) {
  .Call(
    C_plotato_add_datashade_lines,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(x),
    as.numeric(y),
    if (is.null(values)) NULL else as.numeric(values),
    as.integer(nx),
    as.integer(ny),
    agg,
    how,
    cmap,
    as.integer(spread_px),
    isTRUE(dynspread),
    as.numeric(alpha)
  )
  invisible(fig)
}

#' @rdname plt_datashade
#' @param categories 1-based integer category vector (or factor/character vector).
#' @param colors Character vector of category color strings.
plt_datashade_categorical <- function(
  fig,
  x,
  y,
  categories,
  colors,
  ax = 1L,
  nx = 0L,
  ny = 0L,
  how = NULL,
  spread_px = 0L,
  dynspread = FALSE,
  alpha = 1.0
) {
  cats0 <- if (is.character(categories) || is.factor(categories)) {
    as.integer(as.factor(categories)) - 1L
  } else {
    as.integer(categories) - 1L
  }
  .Call(
    C_plotato_add_datashade_categorical,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(x),
    as.numeric(y),
    cats0,
    as.character(colors),
    as.integer(nx),
    as.integer(ny),
    how,
    as.integer(spread_px),
    isTRUE(dynspread),
    as.numeric(alpha)
  )
  invisible(fig)
}

#' @rdname plt_datashade
#' @param gridsize Integer bin count along each axis (default `30L`).
plt_hexbin <- function(
  fig,
  x,
  y,
  ax = 1L,
  gridsize = 30L,
  values = NULL,
  agg = "count",
  how = "linear",
  cmap = "Viridis",
  alpha = 1.0
) {
  g <- as.integer(gridsize)
  if (is.na(g) || g < 2L) {
    stop("`gridsize` must be an integer >= 2.", call. = FALSE)
  }
  plt_datashade(
    fig,
    x = x,
    y = y,
    ax = ax,
    values = values,
    nx = g,
    ny = g,
    agg = agg,
    how = how,
    cmap = cmap,
    spread_px = 0L,
    dynspread = FALSE,
    alpha = alpha
  )
}

#' Dynamical Systems & Phase-Space Plots
#'
#' @param fig A `plotato_figure` object.
#' @param x,y Numeric coordinate vectors.
#' @param stability Integer stability codes (`1` stable, `-1` unstable, `0` saddle, `2` bifurcation).
#' @param ax 1-based subplot index (default `1L`).
#' @param labels Optional character vector of point labels.
#' @param color Optional color string.
#' @param marker_size Marker area in `pt^2` (`0` for default `48`).
#'
#' @return The modified `plotato_figure`, invisibly.
plt_fixed_points <- function(
  fig,
  x,
  y,
  stability,
  ax = 1L,
  labels = NULL,
  color = NULL,
  marker_size = 0.0
) {
  .Call(
    C_plotato_add_fixed_points,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(x),
    as.numeric(y),
    as.integer(stability),
    if (is.null(labels)) NULL else as.character(labels),
    color,
    as.numeric(marker_size)
  )
  invisible(fig)
}

#' @rdname plt_fixed_points
#' @param stable Logical or integer vector marking stable (`TRUE`/`1`) vs unstable (`FALSE`/`0`) points.
#' @param linewidth Line width in points (`0` for default).
#' @param mark_bifurcations Logical; draw bifurcation diamond markers at stability transitions.
plt_bifurcation <- function(
  fig,
  x,
  y,
  stable,
  ax = 1L,
  color = NULL,
  linewidth = 0.0,
  mark_bifurcations = TRUE
) {
  flags <- as.integer(as.logical(stable))
  .Call(
    C_plotato_add_bifurcation,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(x),
    as.numeric(y),
    flags,
    color,
    as.numeric(linewidth),
    isTRUE(mark_bifurcations)
  )
  invisible(fig)
}

#' @rdname plt_fixed_points
#' @param n_arrows Number of directional arrowheads along the trajectory.
#' @param label Optional legend label.
plt_trajectory <- function(
  fig,
  x,
  y,
  ax = 1L,
  color = NULL,
  linewidth = 0.0,
  n_arrows = 3L,
  label = NULL
) {
  .Call(
    C_plotato_add_trajectory,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(x),
    as.numeric(y),
    color,
    as.numeric(linewidth),
    as.integer(n_arrows),
    label
  )
  invisible(fig)
}
