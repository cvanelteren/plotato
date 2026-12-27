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

#' Add a Deterministic Collision-Avoiding Beeswarm Plot
#'
#' Displays individual observations across groups without point overlap using
#' Plotato's deterministic beeswarm packing algorithm.
#'
#' @param fig A `plotato_figure` object.
#' @param groups Named or unnamed list of numeric sample vectors (or a single numeric vector).
#' @param ax 1-based subplot index (default `1L`).
#' @param labels Optional character vector of group labels.
#' @param max_width Maximum swarm width (`0` for default `0.72`).
#' @param marker_size Marker area in `pt^2` (`0` for default).
#' @param horizontal Logical; draw horizontally when `TRUE`.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' groups <- list(
#'   Control = c(11.2, 11.8, 12.1, 12.4, 12.6, 13.0, 11.5, 12.2, 12.8, 11.9),
#'   LowDose = c(13.5, 14.1, 14.4, 14.8, 15.0, 13.9, 14.2, 14.6, 15.3, 14.0),
#'   HighDose = c(16.2, 16.8, 17.4, 17.9, 18.1, 16.6, 17.1, 17.5, 18.4, 17.0)
#' )
#' fig <- plotato_figure(width = 5.6, height = 3.6) |>
#'   plt_beeswarm(groups, marker_size = 26) |>
#'   plt_format(title = "Cytokine Response by Dose", xlabel = "Treatment", ylabel = "IFN-gamma (pg/mL)")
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

#' Add a Single-Hue or Dodged Multi-Hue Boxplot
#'
#' Summarizes sample quartiles, whiskers, and fliers across categories,
#' supporting either a flat list of category vectors or a nested list of hue
#' cohorts containing per-category vectors.
#'
#' @param fig A `plotato_figure` object.
#' @param groups List of numeric vectors (single hue) or nested list `list(hue1 = list(...), ...)`.
#' @param ax 1-based subplot index (default `1L`).
#' @param category_labels Optional character vector of category tick labels.
#' @param hue_labels Optional character vector of hue legend labels.
#' @param group_width Dodged group width (`0` for default).
#' @param horizontal Logical; draw horizontal boxes when `TRUE`.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' cohorts <- list(
#'   WildType = list(Alpine = c(4.1, 4.5, 4.8, 5.2, 5.6), Boreal = c(6.2, 6.7, 7.0, 7.4, 7.8)),
#'   Knockout = list(Alpine = c(3.4, 3.8, 4.0, 4.3, 4.6), Boreal = c(5.1, 5.5, 5.9, 6.2, 6.6))
#' )
#' fig <- plotato_figure(width = 6.0, height = 3.6) |>
#'   plt_boxplot(cohorts) |>
#'   plt_format(title = "Soil Respiration by Biome", xlabel = "Biome", ylabel = "Flux (umol/m^2/s)") |>
#'   plt_legend(loc = "upper left")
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

#' Add a Single-Hue or Dodged Multi-Hue Violin Plot
#'
#' Displays mirrored Gaussian kernel-density estimates with inner quartile
#' summaries across categories and optional hue cohorts.
#'
#' @param fig A `plotato_figure` object.
#' @param groups List of numeric vectors (single hue) or nested list of hue cohorts.
#' @param ax 1-based subplot index (default `1L`).
#' @param category_labels Optional character vector of category tick labels.
#' @param hue_labels Optional character vector of hue legend labels.
#' @param group_width Dodged group width (`0` for default).
#' @param horizontal Logical; draw horizontal violins when `TRUE`.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' expr <- list(
#'   Vehicle = list(Liver = c(2.1, 2.4, 2.7, 2.9, 3.2, 3.5), Cortex = c(3.5, 3.8, 4.1, 4.4, 4.6, 4.9)),
#'   Treated = list(Liver = c(3.4, 3.8, 4.1, 4.5, 4.8, 5.2), Cortex = c(3.7, 4.0, 4.3, 4.5, 4.8, 5.0))
#' )
#' fig <- plotato_figure(width = 6.0, height = 3.6) |>
#'   plt_violin(expr) |>
#'   plt_format(title = "Tissue Transcript Expression", xlabel = "Tissue", ylabel = "log2(TPM + 1)") |>
#'   plt_legend(loc = "upper left")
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

#' Add a Publication-Grade Raincloud Plot
#'
#' Combines a half-KDE density cloud, compact quartile boxplot, optional mean
#' markers, and deterministic beeswarm raw observations for each group.
#'
#' @param fig A `plotato_figure` object.
#' @param groups Named or unnamed list of numeric sample vectors.
#' @param ax 1-based subplot index (default `1L`).
#' @param labels Optional character vector of group labels.
#' @param horizontal Logical; draw horizontal rainclouds when `TRUE`.
#' @param width Cloud width (`0` for default `0.38`).
#' @param show_box Logical; draw quartile box overlay.
#' @param show_means Logical; draw group means.
#' @param show_rain Logical; draw beeswarm rain points.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' idx <- seq_len(35)
#' rt <- list(
#'   Baseline = 210 + 18 * sin(idx) + 6 * cos(2.3 * idx),
#'   SleepDeprived = 245 + 22 * sin(idx + 0.5) + 8 * cos(1.7 * idx),
#'   Caffeine = 192 + 14 * sin(idx + 1.1) + 5 * cos(2.1 * idx)
#' )
#' fig <- plotato_figure(width = 6.2, height = 3.8) |>
#'   plt_raincloud(rt, horizontal = TRUE, show_means = TRUE) |>
#'   plt_format(title = "Visual Reaction Time", xlabel = "Reaction time (ms)", ylabel = "Condition")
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

#' Add a Stacked Overlapping KDE Ridgeline Plot
#'
#' Renders stacked kernel-density ridges across ordered cohorts or time slices,
#' with optional median markers and colormap shading.
#'
#' @param fig A `plotato_figure` object.
#' @param groups Named or unnamed list of numeric sample vectors ordered bottom-to-top.
#' @param ax 1-based subplot index (default `1L`).
#' @param labels Optional character vector of row labels.
#' @param overlap Vertical ridge overlap ratio (`0` for default `1.5`).
#' @param bandwidth KDE bandwidth (`0` for Silverman auto-bandwidth).
#' @param show_medians Logical; draw vertical median ticks.
#' @param cmap Optional colormap name.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' idx <- seq_len(45)
#' temps <- list(
#'   Jan = 2.5 + 3.5 * sin(0.6 * idx) + 1.4 * cos(1.7 * idx),
#'   Apr = 11.4 + 3.5 * sin(0.6 * idx) + 1.4 * cos(1.7 * idx),
#'   Jul = 23.2 + 3.5 * sin(0.6 * idx) + 1.4 * cos(1.7 * idx),
#'   Oct = 12.8 + 3.5 * sin(0.6 * idx) + 1.4 * cos(1.7 * idx)
#' )
#' fig <- plotato_figure(width = 6.0, height = 4.2) |>
#'   plt_ridgeline(temps, overlap = 1.6, show_medians = TRUE, cmap = "Plasma") |>
#'   plt_format(title = "Seasonal Daily Temperature", xlabel = "Temperature (deg C)", ylabel = "Month")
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

#' Add a Squarified Area Treemap
#'
#' Partitions a unit canvas into proportionally sized nested tiles representing
#' positive `values`.
#'
#' @param fig A `plotato_figure` object.
#' @param values Positive numeric vector of tile weights (named vector supplies default labels).
#' @param labels Optional character vector of tile labels.
#' @param ax 1-based subplot index (default `1L`).
#' @param pad Inter-tile padding (`-1` for default `0.015`).
#' @param show_values Logical; display numeric values on tiles.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' phyla <- c(Firmicutes = 46.2, Bacteroidota = 31.8, Actinobacteriota = 10.4, Proteobacteria = 7.9, Verrucomicrobia = 3.7)
#' fig <- plotato_figure(width = 6.0, height = 4.0) |>
#'   plt_treemap(phyla, pad = 0.018, show_values = TRUE) |>
#'   plt_format(title = "Gut Microbiome Phylum Composition (%)")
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

#' Add a Layered Sankey Flow Diagram
#'
#' Draws directed conservation-of-mass or energy flows between `sources` and
#' `targets` with ribbon widths proportional to `values`.
#'
#' @param fig A `plotato_figure` object.
#' @param sources Character vector of edge source node names.
#' @param targets Character vector of edge target node names.
#' @param values Positive numeric vector of flow magnitudes matching `length(sources)`.
#' @param ax 1-based subplot index (default `1L`).
#' @param node_width Node rectangle width (`0` for default `0.035`).
#' @param node_pad Vertical padding between nodes (`-1` for default `0.04`).
#' @param flow_alpha Flow ribbon opacity (`0` for default `0.72`).
#' @param show_values Logical; annotate node totals alongside node labels.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' src <- c("Solar", "Wind", "Gas", "Grid", "Grid", "Grid")
#' dst <- c("Grid", "Grid", "Grid", "Industry", "Buildings", "Transport")
#' vals <- c(42, 58, 65, 72, 61, 32)
#' fig <- plotato_figure(width = 6.8, height = 3.8) |>
#'   plt_sankey(src, dst, vals, flow_alpha = 0.68, show_values = TRUE) |>
#'   plt_format(title = "Regional Energy Balance (TWh)")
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

#' Add Curved Streamline Vector Arrows (Quiver)
#'
#' Integrates a 2D vector field `(u, v)` on grid `(x, y)` using RK4 to draw
#' smooth curved velocity arrows optionally colored by speed.
#'
#' @param fig A `plotato_figure` object.
#' @param x Numeric vector of x grid coordinates (length `ncol(u)`).
#' @param y Numeric vector of y grid coordinates (length `nrow(u)`).
#' @param u Numeric 2D matrix (`length(y) x length(x)`) of horizontal field components.
#' @param v Numeric 2D matrix (`length(y) x length(x)`) of vertical field components.
#' @param ax 1-based subplot index (default `1L`).
#' @param density Streamline seed density (`0` for default `1.2`).
#' @param cmap Optional colormap name coloring arrows by vector magnitude.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' xs <- seq(-2, 2, length.out = 20)
#' ys <- seq(-2, 2, length.out = 20)
#' u <- outer(ys, xs, function(y, x) -y - 0.25 * x)
#' v <- outer(ys, xs, function(y, x) x - 0.25 * y)
#' fig <- plotato_figure(width = 5.4, height = 4.4) |>
#'   plt_quiver(xs, ys, u, v, density = 1.2, cmap = "Viridis") |>
#'   plt_format(title = "Damped Vortex Velocity Field", xlabel = "x (m)", ylabel = "y (m)")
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

#' Add a 2D Vector Field Streamplot
#'
#' Convenience wrapper around `plt_quiver()` with denser streamline seeding
#' (`density = 1.5`) for visualizing continuous fluid or electromagnetic flow.
#'
#' @param fig A `plotato_figure` object.
#' @param x Numeric vector of x grid coordinates (length `ncol(u)`).
#' @param y Numeric vector of y grid coordinates (length `nrow(u)`).
#' @param u Numeric 2D matrix (`length(y) x length(x)`) of horizontal velocity components.
#' @param v Numeric 2D matrix (`length(y) x length(x)`) of vertical velocity components.
#' @param ax 1-based subplot index (default `1L`).
#' @param density Streamline seeding density (default `1.5`).
#' @param cmap Optional colormap name coloring streamlines by speed.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' xs <- seq(-2, 2, length.out = 22)
#' ys <- seq(-2, 2, length.out = 22)
#' u <- outer(ys, xs, function(y, x) 1.0 - x^2 + y)
#' v <- outer(ys, xs, function(y, x) -1.0 + x - y^2)
#' fig <- plotato_figure(width = 5.4, height = 4.4) |>
#'   plt_streamplot(xs, ys, u, v, density = 1.5, cmap = "Plasma") |>
#'   plt_format(title = "Phase Portrait Streamlines", xlabel = "u", ylabel = "v")
plt_streamplot <- function(fig, x, y, u, v, ax = 1L, density = 1.5, cmap = NULL) {
  plt_quiver(fig, x = x, y = y, u = u, v = v, ax = ax, density = density, cmap = cmap)
}

#' Add a Normal Quantile-Quantile (Q-Q) Diagnostic Plot
#'
#' Compares empirical sample quantiles against theoretical standard Normal
#' quantiles with a reference line and optional pointwise confidence envelope.
#'
#' @param fig A `plotato_figure` object.
#' @param samples Numeric vector of sample observations or model residuals.
#' @param ax 1-based subplot index (default `1L`).
#' @param show_ci Logical; draw pointwise confidence envelope.
#' @param ci_level Confidence level in `(0, 1)` (default `0.95`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' idx <- seq_len(60)
#' residuals <- 0.85 * sin(0.9 * idx) + 0.45 * cos(2.1 * idx)
#' fig <- plotato_figure(width = 5.2, height = 4.0) |>
#'   plt_qqplot(residuals, show_ci = TRUE, ci_level = 0.95) |>
#'   plt_format(title = "Residual Normality Check", xlabel = "Theoretical quantiles", ylabel = "Sample quantiles")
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

#' Add a Bland-Altman Method-Comparison Plot
#'
#' Plots paired differences `m1 - m2` against paired means `(m1 + m2) / 2` with
#' mean bias and limits of agreement (`mean +/- loa_sd * SD`).
#'
#' @param fig A `plotato_figure` object.
#' @param m1 Numeric vector of measurements from method 1.
#' @param m2 Paired numeric vector of measurements from method 2.
#' @param ax 1-based subplot index (default `1L`).
#' @param loa_sd Limits-of-agreement multiplier (default `1.96`).
#' @param show_band Logical; shade limits-of-agreement band.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' ref_bp <- c(108, 114, 119, 124, 129, 134, 141, 147, 152, 158)
#' cuff_bp <- c(109.5, 113.2, 120.4, 125.1, 128.0, 135.8, 140.2, 148.6, 151.1, 159.4)
#' fig <- plotato_figure(width = 5.8, height = 3.8) |>
#'   plt_bland_altman(cuff_bp, ref_bp, loa_sd = 1.96, show_band = TRUE) |>
#'   plt_format(title = "Systolic BP Device Agreement", xlabel = "Mean BP (mmHg)", ylabel = "Difference (mmHg)")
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

#' Add a Circular Chord Interaction Diagram
#'
#' Visualizes pairwise directed or symmetric flows from a square numeric matrix
#' `mat` as ribbons connecting perimeter arcs.
#'
#' @param fig A `plotato_figure` object.
#' @param mat Square numeric `n x n` non-negative flow matrix.
#' @param labels Optional character vector of sector labels (defaults to `rownames(mat)`).
#' @param ax 1-based subplot index (default `1L`).
#' @param gap_deg Angular gap in degrees between chord arcs (`-1` for default `1.2`).
#' @param alpha Opacity of interior chord ribbons (`0` for default).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' flows <- matrix(c(0, 18, 24, 9, 15, 0, 21, 7, 28, 19, 0, 11, 8, 6, 10, 0), nrow = 4L, byrow = TRUE)
#' rownames(flows) <- c("North America", "Europe", "Asia", "South America")
#' fig <- plotato_figure(width = 5.4, height = 5.0) |>
#'   plt_chord(flows, gap_deg = 2.0, alpha = 0.58) |>
#'   plt_format(title = "Inter-Regional Trade Flows (B USD)")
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

#' Add a Parallel Coordinates Multivariate Plot
#'
#' Plots multivariate observations across parallel vertical axes with optional
#' per-column `[0, 1]` normalization, class coloring, and smooth spline curves.
#'
#' @param fig A `plotato_figure` object.
#' @param data Numeric matrix or data.frame (`n_rows x n_cols`).
#' @param ax 1-based subplot index (default `1L`).
#' @param columns Optional character vector of column names (defaults to `colnames(data)`).
#' @param group_ids Optional 1-based integer group IDs per row (or factor/character grouping vector).
#' @param group_labels Optional character vector of legend group labels.
#' @param normalize Logical; normalize each column to `[0, 1]`.
#' @param curved Logical; draw smooth Catmull-Rom curves.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' obs <- iris[c(1:10, 51:60, 101:110), 1:4]
#' species <- iris$Species[c(1:10, 51:60, 101:110)]
#' fig <- plotato_figure(width = 6.4, height = 3.8) |>
#'   plt_parallel_coords(obs, group_ids = species, normalize = TRUE, curved = TRUE) |>
#'   plt_format(title = "Iris Morphological Profiles", ylabel = "Normalized value")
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

#' Add a Multi-Axis Radar (Spider) Chart
#'
#' Plots one or more closed profile polygons (rows of `mat`) across radial
#' feature spokes (columns of `mat`).
#'
#' @param fig A `plotato_figure` object.
#' @param mat Numeric matrix of shape `n_series x n_axes`.
#' @param axes_labels Optional character vector of spoke labels (defaults to `colnames(mat)`).
#' @param series_labels Optional character vector of series legend labels (defaults to `rownames(mat)`).
#' @param ax 1-based subplot index (default `1L`).
#' @param n_rings Number of concentric grid rings (`0L` for default `4L`).
#' @param circular Logical; draw circular rings instead of polygons.
#' @param fill_alpha Polygon fill opacity (`-1` for default `0.24`, `0` for outline-only).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' scores <- matrix(c(0.92, 0.88, 0.85, 0.78, 0.82, 0.86, 0.91, 0.90, 0.94, 0.89), nrow = 2L, byrow = TRUE)
#' colnames(scores) <- c("Accuracy", "Recall", "Calibration", "Throughput", "Memory")
#' rownames(scores) <- c("Model A", "Model B")
#' fig <- plotato_figure(width = 5.4, height = 4.6) |>
#'   plt_radar(scores, n_rings = 4L, circular = TRUE, fill_alpha = 0.22) |>
#'   plt_format(title = "Benchmark Profile Comparison") |>
#'   plt_legend(loc = "upper right")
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

#' Compute Two-Sample Welch's t-Test P-Value
#'
#' Computes the two-sided unequal-variance Welch's t-test p-value between
#' numeric sample vectors `a` and `b` in pure Rust.
#'
#' @param a First numeric sample vector.
#' @param b Second numeric sample vector.
#'
#' @return Numeric scalar two-sided p-value in `[0, 1]` (or `NaN` if insufficient samples).
#' @examples
#' ctrl <- c(10.2, 10.8, 11.1, 10.5, 11.4, 10.9)
#' treated <- c(13.1, 13.8, 14.2, 12.9, 13.6, 14.0)
#' pval <- plt_welch_ttest(ctrl, treated)
#' fig <- plotato_figure(width = 5.0, height = 3.6) |>
#'   plt_beeswarm(list(Control = ctrl, Treated = treated)) |>
#'   plt_stat_bracket(0, 1, pvalue = pval)
plt_welch_ttest <- function(a, b) {
  .Call(C_plotato_welch_ttest_pvalue, as.numeric(a), as.numeric(b))
}

#' Compute Two-Sample Mann-Whitney U P-Value
#'
#' Computes the two-sided non-parametric Mann-Whitney U (Wilcoxon rank-sum)
#' p-value comparing numeric sample vectors `a` and `b`.
#'
#' @param a First numeric sample vector.
#' @param b Second numeric sample vector.
#'
#' @return Numeric scalar two-sided p-value in `[0, 1]` (or `NaN` if insufficient samples).
#' @examples
#' baseline <- c(2.1, 2.4, 2.8, 3.0, 2.6, 2.9)
#' stim <- c(4.5, 5.1, 4.8, 5.4, 4.9, 5.2)
#' pval <- plt_mann_whitney_u(baseline, stim)
#' fig <- plotato_figure(width = 5.0, height = 3.6) |>
#'   plt_beeswarm(list(Baseline = baseline, Stimulated = stim)) |>
#'   plt_stat_bracket(0, 1, pvalue = pval)
plt_mann_whitney_u <- function(a, b) {
  .Call(C_plotato_mann_whitney_u_pvalue, as.numeric(a), as.numeric(b))
}

#' Add a Statistical Significance Bracket Overlay
#'
#' Draws a publication-style comparison bracket spanning `[x1, x2]` with
#' automatic significance stars derived from `pvalue` or custom `label` text.
#'
#' @param fig A `plotato_figure` object.
#' @param x1 Left bracket x-axis endpoint.
#' @param x2 Right bracket x-axis endpoint.
#' @param ax 1-based subplot index (default `1L`).
#' @param y Optional bracket y-height (`NaN` for auto-stacking).
#' @param label Optional custom bracket text overriding star formatting.
#' @param pvalue Optional p-value formatted automatically when `label` is `NULL`.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' veh <- c(4.2, 4.5, 4.8, 4.4, 4.7, 4.9)
#' inh <- c(6.1, 6.4, 6.8, 6.2, 6.5, 6.7)
#' pval <- plt_welch_ttest(veh, inh)
#' fig <- plotato_figure(width = 5.2, height = 3.6) |>
#'   plt_beeswarm(list(Vehicle = veh, Inhibitor = inh)) |>
#'   plt_stat_bracket(0, 1, pvalue = pval) |>
#'   plt_format(title = "Target Engagement Assay", ylabel = "Signal (AU)")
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

#' Compute Hierarchical Clustering Leaf Permutation Order
#'
#' Performs agglomerative hierarchical clustering on the rows of `mat` and
#' returns the 1-based optimal leaf permutation indices for heatmap reordering.
#'
#' @param mat Numeric feature matrix (`n_rows x n_cols`).
#' @param metric Distance metric (`"euclidean"`, `"correlation"`, `"cosine"`, `"manhattan"`).
#' @param method Linkage method (`"average"`, `"single"`, `"complete"`, `"ward"`).
#'
#' @return Integer vector of 1-based leaf row indices.
#' @examples
#' expr <- matrix(c(2.1, 1.9, -1.2, -1.0, -1.4, -1.1, 2.0, 1.8, 1.8, 2.2, -1.1, -1.3), nrow = 3L, byrow = TRUE)
#' row_ord <- plt_cluster_order(expr, metric = "euclidean", method = "ward")
#' fig <- plotato_figure(width = 5.0, height = 4.0) |>
#'   plt_heatmap(expr[row_ord, , drop = FALSE], cmap = "RdBu_r") |>
#'   plt_format(title = "Clustered Expression Matrix")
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

#' Add a Hierarchical Clustering Dendrogram
#'
#' Clusters the rows of `mat` and renders the linkage tree on subplot `ax`,
#' storing the 1-based leaf ordering on `attr(fig, "dendrogram_order")`.
#'
#' @param fig A `plotato_figure` object.
#' @param mat Numeric feature matrix (`n_rows x n_cols`).
#' @param ax 1-based subplot index (default `1L`).
#' @param metric Distance metric (`"euclidean"`, `"correlation"`, `"cosine"`, `"manhattan"`).
#' @param method Linkage method (`"average"`, `"single"`, `"complete"`, `"ward"`).
#' @param orientation Dendrogram orientation (`"top"`, `"bottom"`, `"left"`, `"right"`).
#' @param color Optional branch color string.
#' @param linewidth Optional branch line width in points (`0` for default).
#'
#' @return The modified `plotato_figure`, invisibly (with `"dendrogram_order"` attribute set).
#' @examples
#' profiles <- matrix(c(1.0, 1.2, 0.1, 1.1, 1.0, 0.2, 0.1, 0.2, 2.4, 0.2, 0.1, 2.2), nrow = 4L, byrow = TRUE)
#' fig <- plotato_figure(width = 5.6, height = 3.2) |>
#'   plt_dendrogram(profiles, metric = "euclidean", method = "ward", orientation = "top", color = "#2b5b84") |>
#'   plt_format(title = "Sample Linkage Tree", ylabel = "Ward distance")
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

#' Rasterize and Shade a High-Density 2D Point Cloud (Datashader)
#'
#' Aggregates large `(x, y)` point clouds onto a transparent-background RGBA
#' raster layer using Plotato's pure-Rust Datashader engine without overplotting.
#'
#' @param fig A `plotato_figure` object.
#' @param x Numeric vector of horizontal coordinates.
#' @param y Numeric vector of vertical coordinates matching `length(x)`.
#' @param ax 1-based subplot index (default `1L`).
#' @param values Optional numeric value vector for reduction (`mean`, `sum`, `min`, `max`).
#' @param nx Raster grid width in pixels (`0L` for default `600L`).
#' @param ny Raster grid height in pixels (`0L` for default `400L`).
#' @param agg Aggregation reducer (`"count"`, `"sum"`, `"mean"`, `"min"`, `"max"`, `"any"`).
#' @param how Transfer function (`"eq_hist"`, `"log"`, `"cbrt"`, `"linear"`).
#' @param cmap Optional colormap name (default `"Viridis"`).
#' @param spread_px Pixel spreading radius (`0L` for none).
#' @param dynspread Logical; enable adaptive dynamic spreading.
#' @param alpha Layer opacity in `(0, 1]`.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' n <- 20000L
#' theta <- seq(0, 24 * pi, length.out = n)
#' rad <- sqrt(seq(0.05, 1.0, length.out = n))
#' x <- rad * cos(theta) + 0.04 * sin(13 * theta)
#' y <- rad * sin(theta) + 0.04 * cos(17 * theta)
#' fig <- plotato_figure(width = 5.8, height = 4.2) |>
#'   plt_datashade(x, y, nx = 400L, ny = 300L, how = "eq_hist", cmap = "Inferno") |>
#'   plt_format(title = "Phase-Space Density (20k Samples)", xlabel = "q (rad)", ylabel = "p (rad/s)")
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

#' Rasterize and Density-Shade Large 2D Polylines (Datashader)
#'
#' Shades dense ensembles of trajectories `(x, y)` (splitting cleanly at `NA`
#' or `NaN` separators) onto an RGBA density raster.
#'
#' @param fig A `plotato_figure` object.
#' @param x Numeric vector of polyline x coordinates (`NA`/`NaN` separates segments).
#' @param y Numeric vector of polyline y coordinates matching `length(x)`.
#' @param ax 1-based subplot index (default `1L`).
#' @param values Optional numeric value vector for weighted reductions.
#' @param nx Raster grid width in pixels (`0L` for default `600L`).
#' @param ny Raster grid height in pixels (`0L` for default `400L`).
#' @param agg Aggregation reducer (`"count"`, `"sum"`, `"mean"`, `"min"`, `"max"`, `"any"`).
#' @param how Transfer function (`"eq_hist"`, `"log"`, `"cbrt"`, `"linear"`).
#' @param cmap Optional colormap name (default `"Viridis"`).
#' @param spread_px Pixel spreading radius (`0L` for none).
#' @param dynspread Logical; enable adaptive dynamic spreading.
#' @param alpha Layer opacity in `(0, 1]`.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' ts <- seq(0, 10, length.out = 100)
#' xs <- unlist(lapply(1:30, function(k) c(ts, NA_real_)))
#' ys <- unlist(lapply(1:30, function(k) c(sin(ts + 0.08 * k) * exp(-0.08 * ts) + 0.03 * k, NA_real_)))
#' fig <- plotato_figure(width = 6.0, height = 3.8) |>
#'   plt_datashade_lines(xs, ys, nx = 420L, ny = 280L, how = "log", cmap = "Magma") |>
#'   plt_format(title = "Ensemble Trajectory Bundle", xlabel = "Time (s)", ylabel = "State x(t)")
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

#' Rasterize and Blend a Categorical 2D Point Cloud (Datashader)
#'
#' Aggregates multi-class `(x, y)` observations into per-category density
#' channels blended with `colors` onto a transparent-background RGBA raster.
#'
#' @param fig A `plotato_figure` object.
#' @param x Numeric vector of horizontal coordinates.
#' @param y Numeric vector of vertical coordinates matching `length(x)`.
#' @param categories 1-based integer category vector (or factor/character vector).
#' @param colors Character vector of hex/CSS colors, one per category.
#' @param ax 1-based subplot index (default `1L`).
#' @param nx Raster grid width in pixels (`0L` for default `600L`).
#' @param ny Raster grid height in pixels (`0L` for default `400L`).
#' @param how Transfer function (`"eq_hist"`, `"log"`, `"cbrt"`, `"linear"`).
#' @param spread_px Pixel spreading radius (`0L` for none).
#' @param dynspread Logical; enable adaptive dynamic spreading.
#' @param alpha Layer opacity in `(0, 1]`.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' n <- 5000L
#' t <- seq(0, 20 * pi, length.out = n)
#' xs <- c(cos(t) - 1.2, 0.8 * cos(t) + 1.2)
#' ys <- c(sin(t) + 0.3, 0.9 * sin(t) - 0.3)
#' cats <- c(rep("T-cell", n), rep("B-cell", n))
#' fig <- plotato_figure(width = 5.8, height = 4.2) |>
#'   plt_datashade_categorical(xs, ys, cats, colors = c("#1b6ca8", "#d95f02"), nx = 360L, ny = 280L, how = "log") |>
#'   plt_format(title = "Single-Cell UMAP Density", xlabel = "UMAP 1", ylabel = "UMAP 2")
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

#' Add a 2D Binned Density Hexbin Layer
#'
#' Bins dense `(x, y)` observations onto a `gridsize x gridsize` 2D reduction
#' grid using Plotato's Datashader backend.
#'
#' @param fig A `plotato_figure` object.
#' @param x Numeric vector of horizontal coordinates.
#' @param y Numeric vector of vertical coordinates matching `length(x)`.
#' @param ax 1-based subplot index (default `1L`).
#' @param gridsize Integer bin count along each axis (default `30L`).
#' @param values Optional numeric value vector for reduction (`mean`, `sum`, `min`, `max`).
#' @param agg Aggregation reducer (`"count"`, `"sum"`, `"mean"`, `"min"`, `"max"`).
#' @param how Transfer function (`"linear"`, `"log"`, `"cbrt"`, `"eq_hist"`).
#' @param cmap Colormap name (default `"Viridis"`).
#' @param alpha Layer opacity in `(0, 1]` (default `1.0`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' idx <- seq_len(4000)
#' x <- sin(0.13 * idx) + 0.35 * cos(0.71 * idx)
#' y <- 0.7 * x + 0.45 * sin(0.37 * idx)
#' fig <- plotato_figure(width = 5.6, height = 4.2) |>
#'   plt_hexbin(x, y, gridsize = 32L, how = "log", cmap = "Viridis") |>
#'   plt_format(title = "Bivariate Sensor Density", xlabel = "Channel X", ylabel = "Channel Y")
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

#' Plot Dynamical-System Fixed Points and Equilibria
#'
#' Draws Strogatz-style equilibrium markers (filled = stable, hollow = unstable,
#' half-filled = saddle, diamond = bifurcation) at `(x, y)`.
#'
#' @param fig A `plotato_figure` object.
#' @param x Numeric vector of equilibrium x coordinates.
#' @param y Numeric vector of equilibrium y coordinates.
#' @param stability Integer stability codes (`1` stable, `-1` unstable, `0` saddle, `2` bifurcation).
#' @param ax 1-based subplot index (default `1L`).
#' @param labels Optional character vector of equilibrium labels.
#' @param color Optional marker color string.
#' @param marker_size Marker area in `pt^2` (`0` for default `48`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' xs <- seq(-2, 2, length.out = 120)
#' fig <- plotato_figure(width = 5.6, height = 3.8) |>
#'   plt_plot(xs, xs - xs^3, color = "#2b5b84", label = "dx/dt = x - x^3") |>
#'   plt_fixed_points(c(-1, 0, 1), c(0, 0, 0), c(1L, -1L, 1L), labels = c("x*=-1", "x*=0", "x*=+1")) |>
#'   plt_format(title = "Pitchfork Equilibria", xlabel = "State x", ylabel = "dx/dt")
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

#' Plot a Dynamical-System Bifurcation Branch
#'
#' Splits a branch `(x, y)` into solid (stable) and dashed (unstable) segments
#' based on `stable`, optionally marking stability transitions with bifurcation
#' diamonds.
#'
#' @param fig A `plotato_figure` object.
#' @param x Numeric vector of control parameter values.
#' @param y Numeric vector of equilibrium state values.
#' @param stable Logical or integer vector marking stable (`TRUE`/`1`) vs unstable (`FALSE`/`0`) points.
#' @param ax 1-based subplot index (default `1L`).
#' @param color Optional branch stroke color string.
#' @param linewidth Line width in points (`0` for default).
#' @param mark_bifurcations Logical; draw bifurcation diamond markers at stability transitions.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' r <- seq(-1, 2, length.out = 90)
#' r_pos <- seq(0, 2, length.out = 60)
#' fig <- plotato_figure(width = 5.8, height = 3.8) |>
#'   plt_bifurcation(r, rep(0, length(r)), r < 0, color = "#1b6ca8", mark_bifurcations = TRUE) |>
#'   plt_bifurcation(r_pos, sqrt(r_pos), rep(TRUE, length(r_pos)), color = "#1b6ca8") |>
#'   plt_bifurcation(r_pos, -sqrt(r_pos), rep(TRUE, length(r_pos)), color = "#1b6ca8") |>
#'   plt_format(title = "Supercritical Pitchfork Bifurcation", xlabel = "Parameter r", ylabel = "x*")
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

#' Plot a Phase-Space Trajectory with Directional Arrowheads
#'
#' Draws a continuous NaN-safe orbit `(x, y)` decorated with `n_arrows`
#' arc-length-spaced directional flow arrowheads.
#'
#' @param fig A `plotato_figure` object.
#' @param x Numeric vector of horizontal state coordinates.
#' @param y Numeric vector of vertical state coordinates matching `length(x)`.
#' @param ax 1-based subplot index (default `1L`).
#' @param color Optional trajectory color string.
#' @param linewidth Line width in points (`0` for default).
#' @param n_arrows Number of directional arrowheads along the trajectory.
#' @param label Optional legend label.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' t <- seq(0, 4 * pi, length.out = 180)
#' r <- 1.0 + 0.7 * exp(-0.25 * t)
#' fig <- plotato_figure(width = 5.2, height = 4.4) |>
#'   plt_trajectory(r * cos(t), r * sin(t), color = "#d95f02", linewidth = 1.8, n_arrows = 4L, label = "Orbit") |>
#'   plt_format(title = "Hopf Limit Cycle Phase Portrait", xlabel = "x(t)", ylabel = "y(t)")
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
