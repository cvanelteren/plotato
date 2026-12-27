\name{plt_volcano}
\alias{plt_volcano}
\alias{plt_forest}
\alias{plt_kaplan_meier}
\alias{plt_risk_table}
\alias{plt_dose_response}
\alias{plt_manhattan}
\alias{plt_miami}
\alias{plt_scrna_dotplot}
\alias{plt_upset}
\alias{plt_upset_bars}
\alias{plt_upset_matrix}
\alias{plt_upset_set_sizes}
\alias{plt_gene_track}
\alias{plt_phylo_tree}
\alias{plt_seqlogo}
\alias{plt_waterfall}
\alias{plt_swimmer}
\alias{plt_oncoprint}
\alias{plt_ramachandran}
\alias{plt_circos_ideogram}
\alias{plt_cytometry_gate}
\title{Bioinformatics, Clinical Trial, and Genomics Plots}
\description{
Pipe-friendly wrappers for volcano, forest, Kaplan-Meier survival, risk table,
4PL dose-response, GWAS Manhattan and Miami, scRNA-seq dotplot, UpSet,
gene track, phylogenetic tree, sequence logo, RECIST waterfall, swimmer,
OncoPrint, Ramachandran, Circos ideogram, and flow cytometry gate plots.
}
\usage{
plt_volcano(
  fig,
  log2fc,
  pvalues,
  ax = 1L,
  labels = NULL,
  fc_thresh = 1.0,
  p_thresh = 0.05,
  top_n_labels = 8L
)

plt_forest(
  fig,
  estimates,
  ci_low,
  ci_high,
  ax = 1L,
  labels = NULL,
  weights = NULL,
  null_value = 0.0,
  show_pooled = TRUE
)

plt_kaplan_meier(
  fig,
  times,
  events = NULL,
  group = NULL,
  ax = 1L,
  show_ci = TRUE,
  show_censors = TRUE,
  show_median = TRUE,
  show_pvalue = TRUE
)

plt_risk_table(
  fig,
  group_names,
  eval_times,
  counts,
  ax = 1L,
  colors = NULL
)

plt_dose_response(
  fig,
  doses,
  responses,
  group = NULL,
  ax = 1L,
  show_ic50 = TRUE,
  show_replicates = TRUE
)

plt_manhattan(
  fig,
  chroms,
  positions,
  pvalues,
  ax = 1L,
  genome_wide_p = 5e-8,
  suggestive_p = 1e-5
)

plt_miami(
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
)

plt_scrna_dotplot(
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
)

plt_upset(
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
)

plt_upset_bars(
  fig,
  set_names,
  masks,
  ax = 1L,
  sort_by = "frequency",
  min_count = 1L,
  max_intersections = 0L,
  show_counts = TRUE
)

plt_upset_matrix(
  fig,
  set_names,
  masks,
  ax = 1L,
  sort_by = "frequency",
  min_count = 1L,
  max_intersections = 0L,
  show_counts = TRUE
)

plt_upset_set_sizes(
  fig,
  set_names,
  masks,
  ax = 1L,
  sort_by = "frequency",
  min_count = 1L,
  max_intersections = 0L,
  show_counts = TRUE
)

plt_gene_track(fig, spec_json, ax = 1L)

plt_phylo_tree(
  fig,
  newick,
  ax = 1L,
  layout = "rectangular",
  use_branch_lengths = TRUE,
  show_support = TRUE
)

plt_seqlogo(
  fig,
  pwm,
  ax = 1L,
  alphabet = "dna",
  sample_size = 0L
)

plt_waterfall(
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
)

plt_swimmer(fig, spec_json, ax = 1L)

plt_oncoprint(fig, spec_json, ax = 1L)

plt_ramachandran(
  fig,
  phi,
  psi,
  ax = 1L,
  labels = NULL,
  show_crosshairs = TRUE,
  show_region_labels = TRUE,
  label_outliers = TRUE,
  show_legend = TRUE
)

plt_circos_ideogram(fig, spec_json, ax = 1L)

plt_cytometry_gate(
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
)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{log2fc, pvalues}{Log2 fold changes and p-values.}
\item{ax}{1-based integer subplot index (default \code{1L}).}
\item{labels}{Optional character vector of feature/study/residue labels.}
\item{fc_thresh, p_thresh, top_n_labels}{Volcano plot thresholds and top-N callout count.}
\item{estimates, ci_low, ci_high, weights, null_value, show_pooled}{Forest plot effect estimates, confidence intervals, weights, null line, and pooled diamond toggle.}
\item{times, events, group, show_ci, show_censors, show_median, show_pvalue}{Kaplan-Meier survival times, event indicators, grouping vector, and display toggles.}
\item{group_names, eval_times, counts, colors}{Risk table group names, evaluation times, count matrix, and optional colors.}
\item{doses, responses, show_ic50, show_replicates}{Dose-response concentrations, responses (or RECIST categories for \code{plt_waterfall}), and display toggles.}
\item{chroms, positions, genome_wide_p, suggestive_p}{GWAS chromosomes, genomic positions, and significance thresholds.}
\item{chroms_top, pos_top, p_top, labels_top, chroms_bottom, pos_bottom, p_bottom, labels_bottom, top_label, bottom_label}{Miami plot top and bottom GWAS tracks.}
\item{groups, genes, pct_expressed, mean_expr, cmap, vmin, vmax, min_dot_size, max_dot_size, show_grid, gene_label_rotation}{scRNA-seq dotplot cluster/gene names, matrices, and styling.}
\item{set_names, masks, ax_bars, ax_matrix, ax_set_sizes, sort_by, min_count, max_intersections, show_counts}{UpSet set names, bitmask vector or membership matrix, panel indices, and sorting/filtering options.}
\item{spec_json}{Character scalar JSON specification for gene track, swimmer, OncoPrint, or Circos ideogram.}
\item{newick, layout, use_branch_lengths, show_support}{Phylogenetic Newick string and layout options.}
\item{pwm, alphabet, sample_size}{Sequence logo position weight matrix, alphabet, and small-sample correction size.}
\item{patient_ids, change_pct, sort_descending, pd_threshold, pr_threshold, show_thresholds, show_legend}{RECIST waterfall data and threshold options.}
\item{phi, psi, show_crosshairs, show_region_labels, label_outliers}{Ramachandran torsion angles and display toggles.}
\item{x, y, gate_x, gate_y, gate_name, plot_mode, x_logicle, y_logicle, transform_gate_vertices, gate_color}{Flow cytometry events, polygon gate vertices, and logicle scaling options.}
}
\value{
The modified \code{plotato_figure} object, invisibly.
}
\examples{
\dontrun{
fig <- plotato_figure() |>
  plt_volcano(c(-2.5, -0.3, 0.2, 2.8), c(1e-6, 0.4, 0.6, 1e-8), labels = c("G1", "G2", "G3", "G4"))
}
}
