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

#' Bioinformatics, Clinical Trial, and Genomics Plots
#'
#' Pipe-friendly R wrappers for volcano, forest, Kaplan-Meier survival, risk table,
#' 4PL dose-response, GWAS Manhattan and Miami, scRNA-seq dotplot, UpSet,
#' gene track, phylogenetic tree, sequence logo, RECIST waterfall, swimmer,
#' OncoPrint, Ramachandran, Circos ideogram, and flow cytometry gate plots.
#'
#' @param fig A `plotato_figure` object.
#' @param log2fc Numeric vector of log2 fold changes.
#' @param pvalues Numeric vector of p-values.
#' @param ax 1-based subplot index (default `1L`).
#' @param labels Optional character vector of feature/gene labels.
#' @param fc_thresh Absolute log2FC threshold (`-1` for default `1.0`).
#' @param p_thresh P-value significance threshold (`0` for default `0.05`).
#' @param top_n_labels Number of top significant features to annotate.
#'
#' @return The modified `plotato_figure`, invisibly.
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

#' @rdname plt_volcano
#' @param estimates Numeric vector of study effect-size estimates.
#' @param ci_low,ci_high Lower and upper confidence interval bounds.
#' @param weights Optional numeric study weights.
#' @param null_value Null effect reference line (e.g. `0` or `1`).
#' @param show_pooled Logical; append fixed-effect pooled summary diamond.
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

#' @rdname plt_volcano
#' @param times Numeric vector of survival times (or named list of `list(time=..., event=...)` groups).
#' @param events Optional integer/logical event indicators (`1` = event, `0` = censored).
#' @param group Optional grouping factor/character vector matching `times`.
#' @param show_ci Logical; draw Greenwood confidence intervals.
#' @param show_censors Logical; draw censor tick marks.
#' @param show_median Logical; draw median survival guides.
#' @param show_pvalue Logical; display log-rank p-value badge.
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

#' @rdname plt_volcano
#' @param group_names Character vector of survival group names.
#' @param eval_times Numeric vector of evaluation timepoints.
#' @param counts Numeric/integer matrix (`length(group_names) x length(eval_times)`).
#' @param colors Optional character vector of per-group colors.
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

#' @rdname plt_volcano
#' @param doses Numeric vector of positive concentrations/doses.
#' @param responses Numeric vector of measured responses (or `responses` RECIST categories for `plt_waterfall`).
#' @param show_ic50 Logical; annotate fitted IC50/EC50 values.
#' @param show_replicates Logical; plot individual replicate points.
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

#' @rdname plt_volcano
#' @param chroms Character vector of chromosome labels (e.g. `"1"`, `"2"`, `"X"`).
#' @param positions Numeric vector of genomic base-pair positions.
#' @param genome_wide_p Genome-wide significance threshold (default `5e-8`).
#' @param suggestive_p Suggestive significance threshold (default `1e-5`).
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

#' @rdname plt_volcano
#' @param chroms_top,pos_top,p_top,labels_top Top-trait GWAS chromosomes, positions, p-values, and optional labels.
#' @param chroms_bottom,pos_bottom,p_bottom,labels_bottom Bottom-trait GWAS chromosomes, positions, p-values, and optional labels.
#' @param top_label,bottom_label Optional trait labels.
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

#' @rdname plt_volcano
#' @param groups Character vector of cell-type/cluster names.
#' @param genes Character vector of marker gene names.
#' @param pct_expressed Numeric matrix (`length(groups) x length(genes)`) of percent expressed.
#' @param mean_expr Numeric matrix (`length(groups) x length(genes)`) of mean expression.
#' @param cmap Colormap name (default `"Viridis"`).
#' @param vmin,vmax Optional color scale limits (`NaN` for auto).
#' @param min_dot_size,max_dot_size Minimum and maximum dot areas (`0` for defaults).
#' @param show_grid Logical; draw dotplot grid.
#' @param gene_label_rotation Gene label rotation angle in degrees.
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

#' @rdname plt_volcano
#' @param set_names Character vector of set names.
#' @param masks Numeric vector of bitmasks, or logical/numeric `n_items x n_sets` membership matrix.
#' @param ax_bars,ax_matrix,ax_set_sizes 1-based subplot indices for the three UpSet panels.
#' @param sort_by Sort order (`"frequency"`, `"degree"`, or `"degree_desc"`).
#' @param min_count Minimum intersection size to display.
#' @param max_intersections Maximum number of intersections (`0L` for all).
#' @param show_counts Logical; display bar count labels.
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

#' @rdname plt_volcano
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

#' @rdname plt_volcano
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

#' @rdname plt_volcano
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

#' @rdname plt_volcano
#' @param spec_json Character scalar JSON specification.
plt_gene_track <- function(fig, spec_json, ax = 1L) {
  .Call(C_plotato_add_gene_track, assert_figure(fig), resolve_ax(ax), as.character(spec_json))
  invisible(fig)
}

#' @rdname plt_volcano
#' @param newick Newick phylogenetic tree string.
#' @param layout Tree layout (`"rectangular"`, `"slanted"`, or `"circular"`).
#' @param use_branch_lengths Logical; scale edges by branch lengths.
#' @param show_support Logical; show bootstrap/support node labels.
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

#' @rdname plt_volcano
#' @param pwm Numeric position weight matrix (`n_positions x K`).
#' @param alphabet Sequence alphabet (`"dna"`, `"rna"`, or `"protein"`).
#' @param sample_size Optional sample size for small-sample correction (`0L` omits).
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

#' @rdname plt_volcano
#' @param patient_ids Character vector of patient identifiers.
#' @param change_pct Numeric vector of best percent tumor-size changes.
#' @param sort_descending Logical; sort bars descending by change.
#' @param pd_threshold Progressive disease threshold (default `20`).
#' @param pr_threshold Partial response threshold (default `-30`).
#' @param show_thresholds Logical; draw RECIST threshold lines.
#' @param show_legend Logical; show RECIST response legend.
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

#' @rdname plt_volcano
plt_swimmer <- function(fig, spec_json, ax = 1L) {
  .Call(C_plotato_add_swimmer, assert_figure(fig), resolve_ax(ax), as.character(spec_json))
  invisible(fig)
}

#' @rdname plt_volcano
plt_oncoprint <- function(fig, spec_json, ax = 1L) {
  .Call(C_plotato_add_oncoprint, assert_figure(fig), resolve_ax(ax), as.character(spec_json))
  invisible(fig)
}

#' @rdname plt_volcano
#' @param phi,psi Backbone torsion angles in degrees.
#' @param show_crosshairs Logical; draw 0-degree crosshairs.
#' @param show_region_labels Logical; label secondary structure regions.
#' @param label_outliers Logical; annotate outlier residues.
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

#' @rdname plt_volcano
plt_circos_ideogram <- function(fig, spec_json, ax = 1L) {
  .Call(C_plotato_add_circos_ideogram, assert_figure(fig), resolve_ax(ax), as.character(spec_json))
  invisible(fig)
}

#' @rdname plt_volcano
#' @param x,y Flow cytometry event coordinates.
#' @param gate_x,gate_y Polygon gate vertex coordinates.
#' @param gate_name Optional gate label.
#' @param plot_mode Plot rendering mode (`"density"` or `"scatter"`).
#' @param x_logicle,y_logicle Logical; apply Logicle biexponential scaling.
#' @param transform_gate_vertices Logical; transform gate vertices into logicle space.
#' @param gate_color Optional polygon gate stroke color.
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
