# Internal helper: convert an item x set logical/numeric matrix into uint64 bitmasks
encode_upset_masks <- function(masks) {
  if (is.matrix(masks) || is.data.frame(masks)) {
    m <- as.matrix(masks)
    n_sets <- ncol(m)
    if (n_sets > 53L) {
      stop("UpSet membership matrix supports up to 53 sets via numeric bitmasks.", call. = FALSE)
    }
    weights <- 2^(seq_len(n_sets) - 1L)
    out <- as.numeric((m != 0) %*% weights)
    return(out)
  }
  as.numeric(masks)
}

#' Add a Differential-Expression Volcano Plot
#'
#' Plots `log2fc` against `-log10(pvalues)` with fold-change and p-value
#' significance threshold guides, color-coded up/down-regulated features, and
#' automatic top-hit gene annotation.
#'
#' @param fig A `plotato_figure` object.
#' @param log2fc Numeric vector of log2 fold changes.
#' @param pvalues Numeric vector of p-values matching `length(log2fc)`.
#' @param ax 1-based subplot index (default `1L`).
#' @param labels Optional character vector of feature/gene labels.
#' @param fc_thresh Absolute log2FC threshold (`-1` for default `1.0`).
#' @param p_thresh P-value significance threshold (`0` for default `0.05`).
#' @param top_n_labels Number of top significant features to annotate.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' lfc <- c(-3.1, -2.4, -1.7, -0.4, 0.1, 0.3, 1.5, 2.2, 2.9, 3.6)
#' pvals <- c(1e-8, 3e-6, 4e-4, 0.42, 0.81, 0.29, 8e-4, 2e-6, 5e-8, 1e-10)
#' genes <- c("TP53", "BRCA1", "CDKN1A", "ACTB", "GAPDH", "TUBB", "CCND1", "MYC", "EGFR", "VEGFA")
#' fig <- plotato_figure(width = 5.8, height = 4.2) |>
#'   plt_volcano(lfc, pvals, labels = genes, fc_thresh = 1.0, p_thresh = 0.01, top_n_labels = 6L) |>
#'   plt_format(title = "RNA-seq Differential Expression", xlabel = "log2(fold change)", ylabel = "-log10(p-value)")
plt_volcano <- function(
  fig,
  log2fc,
  pvalues,
  ax = 1L,
  labels = NULL,
  fc_thresh = 1.0,
  p_thresh = 0.05,
  top_n_labels = 8L
) {
  .Call(
    C_plotato_add_volcano,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(log2fc),
    as.numeric(pvalues),
    if (is.null(labels)) NULL else as.character(labels),
    as.numeric(fc_thresh),
    as.numeric(p_thresh),
    as.integer(top_n_labels)
  )
  invisible(fig)
}

#' Add a Meta-Analysis Effect-Size Forest Plot
#'
#' Displays study point estimates, confidence intervals, optional inverse-variance
#' marker weights, a null reference line, and an optional pooled summary diamond.
#'
#' @param fig A `plotato_figure` object.
#' @param estimates Numeric vector of study effect-size estimates.
#' @param ci_low Lower confidence interval bounds matching `length(estimates)`.
#' @param ci_high Upper confidence interval bounds matching `length(estimates)`.
#' @param ax 1-based subplot index (default `1L`).
#' @param labels Optional character vector of study labels.
#' @param weights Optional numeric study weights.
#' @param null_value Null effect reference line (e.g. `0` or `1`).
#' @param show_pooled Logical; append fixed-effect pooled summary diamond.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' studies <- c("Cohort A (2021)", "Cohort B (2022)", "Cohort C (2023)", "Cohort D (2024)")
#' est <- c(-0.42, -0.28, -0.51, -0.35)
#' lo <- c(-0.68, -0.55, -0.79, -0.58)
#' hi <- c(-0.16, -0.01, -0.23, -0.12)
#' fig <- plotato_figure(width = 6.2, height = 3.8) |>
#'   plt_forest(est, lo, hi, labels = studies, weights = c(18, 14, 16, 24), null_value = 0, show_pooled = TRUE) |>
#'   plt_format(title = "Meta-Analysis Hazard Ratios", xlabel = "Log hazard ratio", ylabel = "Study")
plt_forest <- function(
  fig,
  estimates,
  ci_low,
  ci_high,
  ax = 1L,
  labels = NULL,
  weights = NULL,
  null_value = 0.0,
  show_pooled = TRUE
) {
  .Call(
    C_plotato_add_forest,
    assert_figure(fig),
    resolve_ax(ax),
    if (is.null(labels)) NULL else as.character(labels),
    as.numeric(estimates),
    as.numeric(ci_low),
    as.numeric(ci_high),
    if (is.null(weights)) NULL else as.numeric(weights),
    as.numeric(null_value),
    isTRUE(show_pooled)
  )
  invisible(fig)
}

#' Add Kaplan-Meier Survival Curves
#'
#' Computes and plots product-limit survival curves with Greenwood 95%
#' confidence intervals, right-censoring ticks, median survival guides, and
#' log-rank test p-value annotation.
#'
#' @param fig A `plotato_figure` object.
#' @param times Numeric vector of survival times (or named list of `list(time=..., event=...)` groups).
#' @param events Optional integer/logical event indicators (`1` = event, `0` = censored).
#' @param group Optional grouping factor/character vector matching `times`.
#' @param ax 1-based subplot index (default `1L`).
#' @param show_ci Logical; draw Greenwood confidence intervals.
#' @param show_censors Logical; draw censor tick marks.
#' @param show_median Logical; draw median survival guides.
#' @param show_pvalue Logical; display log-rank p-value badge.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' times <- c(2.0, 4.5, 6.0, 8.2, 10.5, 12.0, 3.5, 7.0, 11.0, 14.5, 18.0, 21.0)
#' events <- c(1L, 1L, 0L, 1L, 1L, 0L, 1L, 0L, 1L, 0L, 1L, 0L)
#' arm <- c(rep("Standard", 6L), rep("Targeted", 6L))
#' fig <- plotato_figure(width = 6.0, height = 4.0) |>
#'   plt_kaplan_meier(times, events, group = arm, show_ci = TRUE, show_pvalue = TRUE) |>
#'   plt_format(title = "Progression-Free Survival", xlabel = "Time (months)", ylabel = "Survival probability")
plt_kaplan_meier <- function(
  fig,
  times,
  events = NULL,
  group = NULL,
  ax = 1L,
  show_ci = TRUE,
  show_censors = TRUE,
  show_median = TRUE,
  show_pvalue = TRUE
) {
  if (is.list(times) && is.null(events)) {
    glabels <- names(times)
    lens <- vapply(times, function(g) length(g$time), integer(1L))
    t_flat <- unlist(lapply(times, function(g) as.numeric(g$time)), use.names = FALSE)
    e_flat <- unlist(lapply(times, function(g) as.integer(as.logical(g$event))), use.names = FALSE)
  } else {
    t_all <- as.numeric(times)
    e_all <- as.integer(as.logical(events))
    if (is.null(group)) {
      t_flat <- t_all
      e_flat <- e_all
      lens <- length(t_all)
      glabels <- NULL
    } else {
      f <- as.factor(group)
      glabels <- levels(f)
      idx_list <- split(seq_along(t_all), f)
      lens <- vapply(idx_list, length, integer(1L))
      t_flat <- unlist(lapply(idx_list, function(ix) t_all[ix]), use.names = FALSE)
      e_flat <- unlist(lapply(idx_list, function(ix) e_all[ix]), use.names = FALSE)
    }
  }
  .Call(
    C_plotato_add_kaplan_meier,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(t_flat),
    as.integer(e_flat),
    as.numeric(lens),
    if (is.null(glabels)) NULL else as.character(glabels),
    isTRUE(show_ci),
    isTRUE(show_censors),
    isTRUE(show_median),
    isTRUE(show_pvalue)
  )
  invisible(fig)
}

#' Add a Clinical Number-at-Risk Table Panel
#'
#' Renders an aligned number-at-risk table across `eval_times` for each survival
#' cohort, typically stacked beneath `plt_kaplan_meier()`.
#'
#' @param fig A `plotato_figure` object.
#' @param group_names Character vector of survival group names.
#' @param eval_times Numeric vector of evaluation timepoints.
#' @param counts Numeric/integer matrix (`length(group_names) x length(eval_times)`).
#' @param ax 1-based subplot index (default `1L`).
#' @param colors Optional character vector of per-group colors.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' eval_t <- c(0, 6, 12, 18, 24)
#' counts <- matrix(c(120, 98, 72, 48, 25, 124, 112, 95, 76, 54), nrow = 2L, byrow = TRUE)
#' fig <- plotato_figure(width = 6.0, height = 2.0) |>
#'   plt_risk_table(c("Standard", "Immunotherapy"), eval_t, counts, colors = c("#1b6ca8", "#d95f02")) |>
#'   plt_format(xlabel = "Months since randomization")
plt_risk_table <- function(fig, group_names, eval_times, counts, ax = 1L, colors = NULL) {
  if (!is.matrix(counts)) counts <- as.matrix(counts)
  .Call(
    C_plotato_add_risk_table,
    assert_figure(fig),
    resolve_ax(ax),
    as.character(group_names),
    as.numeric(eval_times),
    as.numeric(t(counts)),
    if (is.null(colors)) NULL else as.character(colors)
  )
  invisible(fig)
}

#' Fit and Plot Four-Parameter Logistic (4PL) Dose-Response Curves
#'
#' Fits Hill sigmoid dose-response curves on a logarithmic concentration scale
#' with optional IC50/EC50 vertical guides and raw replicate overlays.
#'
#' @param fig A `plotato_figure` object.
#' @param doses Numeric vector of positive concentrations/doses.
#' @param responses Numeric vector of measured responses matching `length(doses)`.
#' @param group Optional compound/cohort grouping factor matching `length(doses)`.
#' @param ax 1-based subplot index (default `1L`).
#' @param show_ic50 Logical; annotate fitted IC50/EC50 values.
#' @param show_replicates Logical; plot individual replicate points.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' d <- rep(c(1e-3, 1e-2, 1e-1, 1, 10, 100), 2L)
#' r <- c(98, 94, 76, 32, 9, 4, 99, 97, 89, 61, 21, 7)
#' cmpd <- c(rep("Lead A", 6L), rep("Analog B", 6L))
#' fig <- plotato_figure(width = 5.8, height = 3.8) |>
#'   plt_dose_response(d, r, group = cmpd, show_ic50 = TRUE, show_replicates = TRUE) |>
#'   plt_format(title = "Kinase Inhibition Assay", xlabel = "Concentration (uM)", ylabel = "Viability (%)")
plt_dose_response <- function(
  fig,
  doses,
  responses,
  group = NULL,
  ax = 1L,
  show_ic50 = TRUE,
  show_replicates = TRUE
) {
  d_all <- as.numeric(doses)
  r_all <- as.numeric(responses)
  if (is.null(group)) {
    d_flat <- d_all
    r_flat <- r_all
    lens <- length(d_all)
    glabels <- NULL
  } else {
    f <- as.factor(group)
    glabels <- levels(f)
    idx_list <- split(seq_along(d_all), f)
    lens <- vapply(idx_list, length, integer(1L))
    d_flat <- unlist(lapply(idx_list, function(ix) d_all[ix]), use.names = FALSE)
    r_flat <- unlist(lapply(idx_list, function(ix) r_all[ix]), use.names = FALSE)
  }
  .Call(
    C_plotato_add_dose_response,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(d_flat),
    as.numeric(r_flat),
    as.numeric(lens),
    if (is.null(glabels)) NULL else as.character(glabels),
    isTRUE(show_ic50),
    isTRUE(show_replicates)
  )
  invisible(fig)
}

#' Add a GWAS Manhattan Association Plot
#'
#' Plots `-log10(pvalues)` across concatenated genomic chromosomes with
#' alternating chromosome colors and genome-wide/suggestive threshold guides.
#'
#' @param fig A `plotato_figure` object.
#' @param chroms Character vector of chromosome labels (e.g. `"1"`, `"2"`, `"X"`).
#' @param positions Numeric vector of genomic base-pair positions.
#' @param pvalues Numeric vector of association p-values in `(0, 1]`.
#' @param ax 1-based subplot index (default `1L`).
#' @param genome_wide_p Genome-wide significance threshold (default `5e-8`).
#' @param suggestive_p Suggestive significance threshold (default `1e-5`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' chroms <- c(rep("1", 20L), rep("2", 20L), rep("3", 20L))
#' pos <- rep(seq(1e6, 20e6, by = 1e6), 3L)
#' pvals <- rep(0.18, 60L)
#' pvals[c(12L, 34L, 51L)] <- c(2e-9, 8e-7, 4e-10)
#' fig <- plotato_figure(width = 7.0, height = 3.6) |>
#'   plt_manhattan(chroms, pos, pvals, genome_wide_p = 5e-8, suggestive_p = 1e-5) |>
#'   plt_format(title = "GWAS Locus Scan", xlabel = "Chromosome", ylabel = "-log10(p-value)")
plt_manhattan <- function(
  fig,
  chroms,
  positions,
  pvalues,
  ax = 1L,
  genome_wide_p = 5e-8,
  suggestive_p = 1e-5
) {
  .Call(
    C_plotato_add_manhattan,
    assert_figure(fig),
    resolve_ax(ax),
    as.character(chroms),
    as.numeric(positions),
    as.numeric(pvalues),
    as.numeric(genome_wide_p),
    as.numeric(suggestive_p)
  )
  invisible(fig)
}

#' Add a Mirrored Two-Trait GWAS Miami Plot
#'
#' Displays two aligned genome-wide association studies back-to-back on shared
#' chromosomal coordinates for direct pleiotropy comparison.
#'
#' @param fig A `plotato_figure` object.
#' @param chroms_top Character vector of upper-track chromosomes.
#' @param pos_top Numeric vector of upper-track base-pair positions.
#' @param p_top Numeric vector of upper-track p-values.
#' @param chroms_bottom Character vector of lower-track chromosomes.
#' @param pos_bottom Numeric vector of lower-track base-pair positions.
#' @param p_bottom Numeric vector of lower-track p-values.
#' @param ax 1-based subplot index (default `1L`).
#' @param labels_top Optional variant labels for the upper track.
#' @param labels_bottom Optional variant labels for the lower track.
#' @param genome_wide_p Genome-wide significance threshold (default `5e-8`).
#' @param suggestive_p Suggestive significance threshold (default `1e-5`).
#' @param top_label Optional trait label for the upper half.
#' @param bottom_label Optional trait label for the lower half.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' chrs <- c(rep("1", 15L), rep("2", 15L))
#' pos <- rep(seq(1e6, 29e6, by = 2e6), 2L)
#' p_hdl <- rep(0.22, 30L); p_hdl[8L] <- 3e-9
#' p_ldl <- rep(0.22, 30L); p_ldl[22L] <- 6e-10
#' fig <- plotato_figure(width = 7.2, height = 4.4) |>
#'   plt_miami(chrs, pos, p_hdl, chrs, pos, p_ldl, top_label = "HDL-C", bottom_label = "LDL-C") |>
#'   plt_format(title = "Lipid Trait GWAS Comparison")
plt_miami <- function(
  fig,
  chroms_top,
  pos_top,
  p_top,
  chroms_bottom,
  pos_bottom,
  p_bottom,
  ax = 1L,
  labels_top = NULL,
  labels_bottom = NULL,
  genome_wide_p = 5e-8,
  suggestive_p = 1e-5,
  top_label = NULL,
  bottom_label = NULL
) {
  .Call(
    C_plotato_add_miami,
    assert_figure(fig),
    resolve_ax(ax),
    as.character(chroms_top),
    as.numeric(pos_top),
    as.numeric(p_top),
    if (is.null(labels_top)) NULL else as.character(labels_top),
    as.character(chroms_bottom),
    as.numeric(pos_bottom),
    as.numeric(p_bottom),
    if (is.null(labels_bottom)) NULL else as.character(labels_bottom),
    as.numeric(genome_wide_p),
    as.numeric(suggestive_p),
    top_label,
    bottom_label
  )
  invisible(fig)
}

#' Add a Single-Cell RNA-seq Marker Dot Plot
#'
#' Encodes the fraction of expressing cells as dot area (`pct_expressed`) and
#' mean normalized expression as color (`mean_expr`) across clusters and genes.
#'
#' @param fig A `plotato_figure` object.
#' @param groups Character vector of cell-type/cluster names.
#' @param genes Character vector of marker gene names.
#' @param pct_expressed Numeric matrix (`length(groups) x length(genes)`) of percent expressed.
#' @param mean_expr Numeric matrix (`length(groups) x length(genes)`) of mean expression.
#' @param ax 1-based subplot index (default `1L`).
#' @param cmap Colormap name (default `"Viridis"`).
#' @param vmin Optional lower color scale limit (`NaN` for auto).
#' @param vmax Optional upper color scale limit (`NaN` for auto).
#' @param min_dot_size Minimum dot area in `pt^2` (`0` for default).
#' @param max_dot_size Maximum dot area in `pt^2` (`0` for default).
#' @param show_grid Logical; draw dotplot grid.
#' @param gene_label_rotation Gene label rotation angle in degrees.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' clusters <- c("CD4 T", "CD8 T", "B cell", "Monocyte")
#' genes <- c("CD3D", "CD8A", "MS4A1", "LYZ")
#' pct <- matrix(c(0.92, 0.12, 0.02, 0.04, 0.89, 0.86, 0.01, 0.03, 0.03, 0.02, 0.94, 0.05, 0.04, 0.02, 0.03, 0.96), nrow = 4L, byrow = TRUE)
#' expr <- matrix(c(2.4, 0.3, 0.1, 0.1, 2.2, 2.7, 0.0, 0.1, 0.1, 0.1, 3.1, 0.2, 0.2, 0.1, 0.1, 3.5), nrow = 4L, byrow = TRUE)
#' fig <- plotato_figure(width = 6.2, height = 3.8) |>
#'   plt_scrna_dotplot(clusters, genes, pct, expr, cmap = "Reds") |>
#'   plt_format(title = "PBMC Canonical Marker Expression")
plt_scrna_dotplot <- function(
  fig,
  groups,
  genes,
  pct_expressed,
  mean_expr,
  ax = 1L,
  cmap = "Viridis",
  vmin = NaN,
  vmax = NaN,
  min_dot_size = 0.0,
  max_dot_size = 0.0,
  show_grid = TRUE,
  gene_label_rotation = 45.0
) {
  if (!is.matrix(pct_expressed)) pct_expressed <- as.matrix(pct_expressed)
  if (!is.matrix(mean_expr)) mean_expr <- as.matrix(mean_expr)
  .Call(
    C_plotato_add_scrna_dotplot,
    assert_figure(fig),
    resolve_ax(ax),
    as.character(groups),
    as.character(genes),
    as.numeric(t(pct_expressed)),
    as.numeric(t(mean_expr)),
    cmap,
    as.numeric(vmin),
    as.numeric(vmax),
    as.numeric(min_dot_size),
    as.numeric(max_dot_size),
    isTRUE(show_grid),
    as.numeric(gene_label_rotation)
  )
  invisible(fig)
}

#' Add a Complete Synchronized Multi-Panel UpSet Diagram
#'
#' Populates all three aligned UpSet panels (intersection cardinality bars,
#' connected dot-matrix membership grid, and horizontal per-set size bars)
#' across three subplots of `fig`.
#'
#' @param fig A `plotato_figure` object with at least 3 subplots.
#' @param set_names Character vector of ordered set names (up to 53 sets for matrix input).
#' @param masks Numeric vector of integer bitmasks, or logical/numeric `n_items x n_sets` indicator matrix/data.frame.
#' @param ax_bars 1-based subplot index for the intersection bars panel.
#' @param ax_matrix 1-based subplot index for the dot-matrix panel.
#' @param ax_set_sizes 1-based subplot index for the horizontal set-sizes panel.
#' @param sort_by Intersection sort order (`"frequency"`, `"degree"`, or `"degree_desc"`).
#' @param min_count Minimum intersection size to display.
#' @param max_intersections Maximum number of intersections (`0L` for all).
#' @param show_counts Logical; display numeric bar count labels.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' sets <- c("RNA-seq", "ATAC-seq", "ChIP-seq", "CRISPR")
#' mem <- matrix(c(
#'   1, 1, 1, 1,  1, 1, 1, 0,  1, 1, 0, 1,  1, 0, 1, 0,
#'   1, 0, 0, 1,  0, 1, 1, 0,  0, 1, 0, 0,  1, 1, 0, 0
#' ), ncol = 4L, byrow = TRUE)
#' fig <- plotato_figure(2L, 2L, width = 7.4, height = 5.2) |>
#'   plt_upset(sets, mem, ax_bars = 2L, ax_matrix = 4L, ax_set_sizes = 3L, sort_by = "frequency") |>
#'   plt_suptitle("Multi-Omics Target Overlap (UpSet)")
plt_upset <- function(
  fig,
  set_names,
  masks,
  ax_bars = 1L,
  ax_matrix = 2L,
  ax_set_sizes = 3L,
  sort_by = "frequency",
  min_count = 1L,
  max_intersections = 0L,
  show_counts = TRUE
) {
  .Call(
    C_plotato_add_upset,
    assert_figure(fig),
    resolve_ax(ax_bars),
    resolve_ax(ax_matrix),
    resolve_ax(ax_set_sizes),
    as.character(set_names),
    encode_upset_masks(masks),
    sort_by,
    as.integer(min_count),
    as.integer(max_intersections),
    isTRUE(show_counts)
  )
  invisible(fig)
}

#' Add the Intersection Cardinality Bar Panel of an UpSet Diagram
#'
#' Renders only the vertical intersection-size bar chart panel onto subplot `ax`
#' for custom UpSet layouts.
#'
#' @param fig A `plotato_figure` object.
#' @param set_names Character vector of ordered set names.
#' @param masks Numeric vector of integer bitmasks, or logical/numeric `n_items x n_sets` indicator matrix.
#' @param ax 1-based subplot index (default `1L`).
#' @param sort_by Intersection sort order (`"frequency"`, `"degree"`, or `"degree_desc"`).
#' @param min_count Minimum intersection size to display.
#' @param max_intersections Maximum number of intersections (`0L` for all).
#' @param show_counts Logical; display bar count labels.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' sets <- c("RNA-seq", "ATAC-seq", "ChIP-seq")
#' mem <- matrix(c(1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0), ncol = 3L, byrow = TRUE)
#' fig <- plotato_figure(width = 6.0, height = 3.2) |>
#'   plt_upset_bars(sets, mem, sort_by = "frequency", show_counts = TRUE) |>
#'   plt_format(title = "Intersection Cardinalities")
plt_upset_bars <- function(
  fig,
  set_names,
  masks,
  ax = 1L,
  sort_by = "frequency",
  min_count = 1L,
  max_intersections = 0L,
  show_counts = TRUE
) {
  .Call(
    C_plotato_add_upset_bars,
    assert_figure(fig),
    resolve_ax(ax),
    as.character(set_names),
    encode_upset_masks(masks),
    sort_by,
    as.integer(min_count),
    as.integer(max_intersections),
    isTRUE(show_counts)
  )
  invisible(fig)
}

#' Add the Connected Dot-Matrix Panel of an UpSet Diagram
#'
#' Renders only the set-membership dot-matrix grid aligned with
#' `plt_upset_bars()` onto subplot `ax`.
#'
#' @param fig A `plotato_figure` object.
#' @param set_names Character vector of ordered set names.
#' @param masks Numeric vector of integer bitmasks, or logical/numeric `n_items x n_sets` indicator matrix.
#' @param ax 1-based subplot index (default `1L`).
#' @param sort_by Intersection sort order matching `plt_upset_bars()`.
#' @param min_count Minimum intersection size to display.
#' @param max_intersections Maximum number of intersections (`0L` for all).
#' @param show_counts Logical; retain synchronized count annotations.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' sets <- c("RNA-seq", "ATAC-seq", "ChIP-seq")
#' mem <- matrix(c(1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0), ncol = 3L, byrow = TRUE)
#' fig <- plotato_figure(width = 6.0, height = 2.8) |>
#'   plt_upset_matrix(sets, mem, sort_by = "frequency") |>
#'   plt_format(title = "Set Membership Matrix")
plt_upset_matrix <- function(
  fig,
  set_names,
  masks,
  ax = 1L,
  sort_by = "frequency",
  min_count = 1L,
  max_intersections = 0L,
  show_counts = TRUE
) {
  .Call(
    C_plotato_add_upset_matrix,
    assert_figure(fig),
    resolve_ax(ax),
    as.character(set_names),
    encode_upset_masks(masks),
    sort_by,
    as.integer(min_count),
    as.integer(max_intersections),
    isTRUE(show_counts)
  )
  invisible(fig)
}

#' Add the Horizontal Set-Sizes Panel of an UpSet Diagram
#'
#' Renders only the horizontal per-set total size bars aligned with
#' `plt_upset_matrix()` onto subplot `ax`.
#'
#' @param fig A `plotato_figure` object.
#' @param set_names Character vector of ordered set names.
#' @param masks Numeric vector of integer bitmasks, or logical/numeric `n_items x n_sets` indicator matrix.
#' @param ax 1-based subplot index (default `1L`).
#' @param sort_by Intersection sort order kept consistent with companion panels.
#' @param min_count Minimum intersection size to display.
#' @param max_intersections Maximum number of intersections (`0L` for all).
#' @param show_counts Logical; display per-set totals beside each bar.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' sets <- c("RNA-seq", "ATAC-seq", "ChIP-seq")
#' mem <- matrix(c(1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0), ncol = 3L, byrow = TRUE)
#' fig <- plotato_figure(width = 3.8, height = 2.8) |>
#'   plt_upset_set_sizes(sets, mem, show_counts = TRUE) |>
#'   plt_format(title = "Assay Set Sizes")
plt_upset_set_sizes <- function(
  fig,
  set_names,
  masks,
  ax = 1L,
  sort_by = "frequency",
  min_count = 1L,
  max_intersections = 0L,
  show_counts = TRUE
) {
  .Call(
    C_plotato_add_upset_set_sizes,
    assert_figure(fig),
    resolve_ax(ax),
    as.character(set_names),
    encode_upset_masks(masks),
    sort_by,
    as.integer(min_count),
    as.integer(max_intersections),
    isTRUE(show_counts)
  )
  invisible(fig)
}

#' Add a Genomic Exon-Intron Gene Structure / Sashimi Track
#'
#' Renders transcript exons, UTRs, directional intron chevrons, and optional
#' RNA-seq coverage and splice-junction arcs from a JSON specification.
#'
#' @param fig A `plotato_figure` object.
#' @param spec_json Character scalar JSON specification containing `name`, `strand`, `exons`, and optional `coverage`/`junctions`.
#' @param ax 1-based subplot index (default `1L`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' spec <- paste0(
#'   '{"name":"TP53-201","strand":"+","exons":[',
#'   '{"start":1000,"end":1250,"kind":"utr"},{"start":1250,"end":1650,"kind":"cds"},',
#'   '{"start":2300,"end":2850,"kind":"cds"},{"start":3600,"end":4100,"kind":"cds"}],',
#'   '"junctions":[{"start":1650,"end":2300,"reads":48},{"start":1650,"end":3600,"reads":11}]}'
#' )
#' fig <- plotato_figure(width = 6.8, height = 3.0) |>
#'   plt_gene_track(spec) |>
#'   plt_format(title = "Alternative Exon Skipping (Sashimi)", xlabel = "Genomic coordinate (bp)")
plt_gene_track <- function(fig, spec_json, ax = 1L) {
  .Call(C_plotato_add_gene_track, assert_figure(fig), resolve_ax(ax), as.character(spec_json))
  invisible(fig)
}

#' Render a Phylogenetic Tree from a Newick String
#'
#' Parses a Newick phylogeny string and renders a rectangular, slanted, or
#' circular cladogram/phylogram with optional internal support labels.
#'
#' @param fig A `plotato_figure` object.
#' @param newick Newick phylogenetic tree string.
#' @param ax 1-based subplot index (default `1L`).
#' @param layout Tree layout (`"rectangular"`, `"slanted"`, or `"circular"`).
#' @param use_branch_lengths Logical; scale edges by branch lengths.
#' @param show_support Logical; show bootstrap/support node labels.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' nwk <- "((Human:0.06,Chimp:0.07)99:0.12,(Gorilla:0.10,Orangutan:0.18)95:0.09);"
#' fig <- plotato_figure(width = 5.8, height = 3.8) |>
#'   plt_phylo_tree(nwk, layout = "rectangular", use_branch_lengths = TRUE, show_support = TRUE) |>
#'   plt_format(title = "Primate COI Phylogeny", xlabel = "Substitutions per site")
plt_phylo_tree <- function(
  fig,
  newick,
  ax = 1L,
  layout = "rectangular",
  use_branch_lengths = TRUE,
  show_support = TRUE
) {
  .Call(
    C_plotato_add_phylo_tree,
    assert_figure(fig),
    resolve_ax(ax),
    as.character(newick),
    layout,
    isTRUE(use_branch_lengths),
    isTRUE(show_support)
  )
  invisible(fig)
}

#' Add a Shannon Information-Content Sequence Logo
#'
#' Renders stacked nucleotide or amino-acid motif glyphs scaled by Shannon
#' information content in bits from a position weight matrix `pwm`.
#'
#' @param fig A `plotato_figure` object.
#' @param pwm Numeric position weight matrix (`n_positions x K`).
#' @param ax 1-based subplot index (default `1L`).
#' @param alphabet Sequence alphabet (`"dna"`, `"rna"`, or `"protein"`).
#' @param sample_size Optional sample size for small-sample correction (`0L` omits).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' pwm <- matrix(c(
#'   0.05, 0.05, 0.05, 0.85,  0.88, 0.04, 0.04, 0.04,
#'   0.05, 0.05, 0.05, 0.85,  0.90, 0.03, 0.03, 0.04,
#'   0.82, 0.06, 0.06, 0.06,  0.78, 0.07, 0.08, 0.07
#' ), nrow = 6L, byrow = TRUE)
#' fig <- plotato_figure(width = 6.2, height = 2.8) |>
#'   plt_seqlogo(pwm, alphabet = "dna", sample_size = 120L) |>
#'   plt_format(title = "TATA-Box Core Promoter Motif", xlabel = "Position (bp)", ylabel = "Bits")
plt_seqlogo <- function(fig, pwm, ax = 1L, alphabet = "dna", sample_size = 0L) {
  if (!is.matrix(pwm)) pwm <- as.matrix(pwm)
  .Call(
    C_plotato_add_seqlogo,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(t(pwm)),
    as.integer(nrow(pwm)),
    alphabet,
    as.integer(sample_size)
  )
  invisible(fig)
}

#' Add an Oncology RECIST Best Tumor-Response Waterfall Chart
#'
#' Displays sorted per-patient best percentage tumor-size changes with
#' progressive-disease (`+20%`) and partial-response (`-30%`) threshold lines.
#'
#' @param fig A `plotato_figure` object.
#' @param patient_ids Character vector of patient identifiers.
#' @param change_pct Numeric vector of best percent tumor-size changes.
#' @param ax 1-based subplot index (default `1L`).
#' @param responses Optional RECIST category vector (`"CR"`, `"PR"`, `"SD"`, `"PD"`).
#' @param sort_descending Logical; sort bars descending by change.
#' @param pd_threshold Progressive disease threshold (default `20`).
#' @param pr_threshold Partial response threshold (default `-30`).
#' @param show_thresholds Logical; draw RECIST threshold lines.
#' @param show_legend Logical; show RECIST response legend.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' pids <- paste0("PT0", 1:8)
#' chg <- c(34, 22, 8, -12, -28, -45, -68, -92)
#' fig <- plotato_figure(width = 6.4, height = 3.8) |>
#'   plt_waterfall(pids, chg, sort_descending = TRUE, show_thresholds = TRUE, show_legend = TRUE) |>
#'   plt_format(title = "Phase II Best Lesion Response", xlabel = "Patient", ylabel = "Change from baseline (%)")
plt_waterfall <- function(
  fig,
  patient_ids,
  change_pct,
  ax = 1L,
  responses = NULL,
  sort_descending = TRUE,
  pd_threshold = 20.0,
  pr_threshold = -30.0,
  show_thresholds = TRUE,
  show_legend = TRUE
) {
  .Call(
    C_plotato_add_waterfall,
    assert_figure(fig),
    resolve_ax(ax),
    as.character(patient_ids),
    as.numeric(change_pct),
    if (is.null(responses)) NULL else as.character(responses),
    isTRUE(sort_descending),
    as.numeric(pd_threshold),
    as.numeric(pr_threshold),
    isTRUE(show_thresholds),
    isTRUE(show_legend)
  )
  invisible(fig)
}

#' Add a Clinical Trial Swimmer-Lane Timeline
#'
#' Plots per-patient treatment duration bars, ongoing response arrows, and
#' overlaid clinical milestone markers from a JSON specification.
#'
#' @param fig A `plotato_figure` object.
#' @param spec_json Character scalar JSON specification containing `patients` and timeline options.
#' @param ax 1-based subplot index (default `1L`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' spec <- paste0(
#'   '{"time_unit":"months","sort_by_duration":true,"patients":[',
#'   '{"patient_id":"P01","duration":18.5,"cohort":"Arm A","ongoing":true,"events":[{"time":4.0,"kind":"PR"}]},',
#'   '{"patient_id":"P02","duration":13.0,"cohort":"Arm A","ongoing":false,"events":[{"time":3.5,"kind":"PR"}]},',
#'   '{"patient_id":"P03","duration":9.5,"cohort":"Arm B","ongoing":true,"events":[{"time":5.0,"kind":"SD"}]}]}'
#' )
#' fig <- plotato_figure(width = 6.6, height = 3.8) |>
#'   plt_swimmer(spec) |>
#'   plt_format(title = "Oncology Duration of Response")
plt_swimmer <- function(fig, spec_json, ax = 1L) {
  .Call(C_plotato_add_swimmer, assert_figure(fig), resolve_ax(ax), as.character(spec_json))
  invisible(fig)
}

#' Add a Genomic OncoPrint Somatic Alteration Matrix
#'
#' Renders a multi-hit somatic mutation and copy-number landscape across genes
#' and tumor samples with optional MEMo mutual-exclusivity sorting.
#'
#' @param fig A `plotato_figure` object.
#' @param spec_json Character scalar JSON specification containing `gene_names`, `sample_names`, and `alterations`.
#' @param ax 1-based subplot index (default `1L`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' spec <- paste0(
#'   '{"gene_names":["TP53","KRAS","PIK3CA"],"sample_names":["S1","S2","S3","S4","S5","S6"],',
#'   '"alterations":[["missense","truncating","missense","","missense",""],',
#'   '["","missense","amp","missense","",""],["","","","missense","amp",""]]}'
#' )
#' fig <- plotato_figure(width = 6.8, height = 3.6) |>
#'   plt_oncoprint(spec) |>
#'   plt_format(title = "Driver Alteration Landscape")
plt_oncoprint <- function(fig, spec_json, ax = 1L) {
  .Call(C_plotato_add_oncoprint, assert_figure(fig), resolve_ax(ax), as.character(spec_json))
  invisible(fig)
}

#' Add a Protein Backbone Ramachandran Torsion-Angle Diagram
#'
#' Plots backbone `(phi, psi)` dihedral angles over favored and allowed
#' secondary-structure contours with automatic outlier highlighting.
#'
#' @param fig A `plotato_figure` object.
#' @param phi Numeric vector of backbone phi torsion angles in degrees (`[-180, 180]`).
#' @param psi Numeric vector of backbone psi torsion angles in degrees matching `length(phi)`.
#' @param ax 1-based subplot index (default `1L`).
#' @param labels Optional character vector of residue names for annotating outliers.
#' @param show_crosshairs Logical; draw 0-degree crosshairs.
#' @param show_region_labels Logical; label secondary structure regions.
#' @param label_outliers Logical; annotate outlier residues.
#' @param show_legend Logical; display conformation region legend.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' phi <- c(-62, -58, -65, -125, -135, -118, 58, 95)
#' psi <- c(-44, -41, -47, 132, 145, 128, 42, -120)
#' res <- c("Ala12", "Leu13", "Val14", "Ile31", "Phe32", "Tyr33", "Gly55", "Asp78")
#' fig <- plotato_figure(width = 5.2, height = 4.8) |>
#'   plt_ramachandran(phi, psi, labels = res, label_outliers = TRUE) |>
#'   plt_format(title = "Cryo-EM Backbone Validation", xlabel = "Phi (deg)", ylabel = "Psi (deg)")
plt_ramachandran <- function(
  fig,
  phi,
  psi,
  ax = 1L,
  labels = NULL,
  show_crosshairs = TRUE,
  show_region_labels = TRUE,
  label_outliers = TRUE,
  show_legend = TRUE
) {
  .Call(
    C_plotato_add_ramachandran,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(phi),
    as.numeric(psi),
    if (is.null(labels)) NULL else as.character(labels),
    isTRUE(show_crosshairs),
    isTRUE(show_region_labels),
    isTRUE(label_outliers),
    isTRUE(show_legend)
  )
  invisible(fig)
}

#' Add a Circular Circos Genomic Ideogram Diagram
#'
#' Renders circular chromosome ideograms with optional concentric radial tracks
#' and interior synteny or structural-variant ribbons from a JSON specification.
#'
#' @param fig A `plotato_figure` object.
#' @param spec_json Character scalar JSON specification defining `chromosomes`, optional `tracks`, and `ribbons`.
#' @param ax 1-based subplot index (default `1L`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' spec <- paste0(
#'   '{"chromosomes":[{"name":"chr1","length":249},{"name":"chr2","length":242},{"name":"chr3","length":198}],',
#'   '"ribbons":[{"src_chrom":"chr1","src_start":40,"src_end":75,"dst_chrom":"chr3","dst_start":60,"dst_end":95}]}'
#' )
#' fig <- plotato_figure(width = 5.4, height = 5.4) |>
#'   plt_circos_ideogram(spec) |>
#'   plt_format(title = "Syntenic Rearrangement Map")
plt_circos_ideogram <- function(fig, spec_json, ax = 1L) {
  .Call(C_plotato_add_circos_ideogram, assert_figure(fig), resolve_ax(ax), as.character(spec_json))
  invisible(fig)
}

#' Add a Flow Cytometry Polygon Gating Plot
#'
#' Displays single-cell cytometry events `(x, y)` overlaid with a closed
#' polygon gate `(gate_x, gate_y)`, automatic point-in-polygon classification,
#' gated percentage badge, and optional biexponential Logicle transforms.
#'
#' @param fig A `plotato_figure` object.
#' @param x Numeric vector of first-channel cytometry events (e.g. CD4-FITC).
#' @param y Numeric vector of second-channel cytometry events matching `length(x)`.
#' @param gate_x Numeric vector of polygon gate x vertices.
#' @param gate_y Numeric vector of polygon gate y vertices matching `length(gate_x)`.
#' @param ax 1-based subplot index (default `1L`).
#' @param gate_name Optional gated population label.
#' @param plot_mode Plot rendering mode (`"density"` or `"scatter"`).
#' @param x_logicle Logical; apply Logicle biexponential transform to `x`.
#' @param y_logicle Logical; apply Logicle biexponential transform to `y`.
#' @param transform_gate_vertices Logical; transform gate vertices into Logicle space.
#' @param show_counts Logical; include raw gated event count alongside percentage.
#' @param show_legend Logical; show gated vs ungated legend.
#' @param gate_color Optional polygon gate stroke color.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' idx <- seq_len(60)
#' cd4 <- c(1.2 + 0.3 * sin(idx), 3.6 + 0.35 * cos(idx))
#' cd8 <- c(3.4 + 0.3 * cos(idx), 1.1 + 0.25 * sin(idx))
#' fig <- plotato_figure(width = 5.6, height = 4.4) |>
#'   plt_cytometry_gate(cd4, cd8, c(2.6, 4.4, 4.4, 2.6), c(0.4, 0.4, 2.0, 2.0), gate_name = "CD4+CD8-", gate_color = "#c0392b") |>
#'   plt_format(title = "T-Cell Gating", xlabel = "CD4-FITC (log10)", ylabel = "CD8-PE (log10)")
plt_cytometry_gate <- function(
  fig,
  x,
  y,
  gate_x,
  gate_y,
  ax = 1L,
  gate_name = NULL,
  plot_mode = "density",
  x_logicle = FALSE,
  y_logicle = FALSE,
  transform_gate_vertices = FALSE,
  show_counts = TRUE,
  show_legend = TRUE,
  gate_color = NULL
) {
  .Call(
    C_plotato_add_cytometry_gate,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(x),
    as.numeric(y),
    as.numeric(gate_x),
    as.numeric(gate_y),
    gate_name,
    plot_mode,
    isTRUE(x_logicle),
    isTRUE(y_logicle),
    isTRUE(transform_gate_vertices),
    isTRUE(show_counts),
    isTRUE(show_legend),
    gate_color
  )
  invisible(fig)
}
