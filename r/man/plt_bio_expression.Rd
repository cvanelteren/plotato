\name{plt_bio_expression}
\alias{plt_volcano}
\alias{plt_forest}
\alias{plt_scrna_dotplot}
\alias{plt_cytometry_gate}
\title{Differential Expression, Meta-Analysis, scRNA-seq Dotplots, and Cytometry Gating}
\description{
Visualize transcriptomics, meta-analyses, and single-cell assays with volcano plots, inverse-variance forest plots, scRNA-seq marker dot plots, and polygon-gated flow cytometry charts.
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
\item{log2fc}{Numeric vector of log2 fold changes.}
\item{pvalues}{Numeric vector of p-values matching \code{length(log2fc)}.}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{labels}{Optional character vector of feature/gene labels.}
\item{fc_thresh}{Absolute log2FC threshold (\code{-1} for default \code{1.0}).}
\item{p_thresh}{P-value significance threshold (\code{0} for default \code{0.05}).}
\item{top_n_labels}{Number of top significant features to annotate.}
\item{estimates}{Numeric vector of study effect-size estimates.}
\item{ci_low}{Lower confidence interval bounds matching \code{length(estimates)}.}
\item{ci_high}{Upper confidence interval bounds matching \code{length(estimates)}.}
\item{weights}{Optional numeric study weights.}
\item{null_value}{Null effect reference line (e.g. \code{0} or \code{1}).}
\item{show_pooled}{Logical; append fixed-effect pooled summary diamond.}
\item{groups}{Character vector of cell-type/cluster names.}
\item{genes}{Character vector of marker gene names.}
\item{pct_expressed}{Numeric matrix (\code{length(groups) x length(genes)}) of percent expressed.}
\item{mean_expr}{Numeric matrix (\code{length(groups) x length(genes)}) of mean expression.}
\item{cmap}{Colormap name (default \code{"Viridis"}).}
\item{vmin}{Optional lower color scale limit (\code{NaN} for auto).}
\item{vmax}{Optional upper color scale limit (\code{NaN} for auto).}
\item{min_dot_size}{Minimum dot area in \code{pt^2} (\code{0} for default).}
\item{max_dot_size}{Maximum dot area in \code{pt^2} (\code{0} for default).}
\item{show_grid}{Logical; draw dotplot grid.}
\item{gene_label_rotation}{Gene label rotation angle in degrees.}
\item{x}{Numeric vector of first-channel cytometry events (e.g. CD4-FITC).}
\item{y}{Numeric vector of second-channel cytometry events matching \code{length(x)}.}
\item{gate_x}{Numeric vector of polygon gate x vertices.}
\item{gate_y}{Numeric vector of polygon gate y vertices matching \code{length(gate_x)}.}
\item{gate_name}{Optional gated population label.}
\item{plot_mode}{Plot rendering mode (\code{"density"} or \code{"scatter"}).}
\item{x_logicle}{Logical; apply Logicle biexponential transform to \code{x}.}
\item{y_logicle}{Logical; apply Logicle biexponential transform to \code{y}.}
\item{transform_gate_vertices}{Logical; transform gate vertices into Logicle space.}
\item{show_counts}{Logical; include raw gated event count alongside percentage.}
\item{show_legend}{Logical; show gated vs ungated legend.}
\item{gate_color}{Optional polygon gate stroke color.}
}
\value{
Each biosciences plot builder returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
lfc <- c(-3.1, -2.4, -1.7, -0.4, 0.1, 0.3, 1.5, 2.2, 2.9, 3.6)
pvals <- c(1e-8, 3e-6, 4e-4, 0.42, 0.81, 0.29, 8e-4, 2e-6, 5e-8, 1e-10)
genes <- c("TP53", "BRCA1", "CDKN1A", "ACTB", "GAPDH", "TUBB", "CCND1", "MYC",
  "EGFR", "VEGFA")
clusters <- c("CD4 T", "CD8 T", "B cell", "Monocyte")
markers <- c("CD3D", "CD8A", "MS4A1", "LYZ")
pct <- matrix(c(0.92, 0.12, 0.02, 0.04, 0.89, 0.86, 0.01, 0.03, 0.03, 0.02, 0.94,
  0.05, 0.04, 0.02, 0.03, 0.96), nrow = 4L, byrow = TRUE)
expr <- matrix(c(2.4, 0.3, 0.1, 0.1, 2.2, 2.7, 0.0, 0.1, 0.1, 0.1, 3.1, 0.2, 0.2,
  0.1, 0.1, 3.5), nrow = 4L, byrow = TRUE)
fig <- plotato_figure(1L, 2L, width = 9.0, height = 4.0) |>
  plt_volcano(lfc, pvals, ax = 1L, labels = genes, fc_thresh = 1.0,
    p_thresh = 0.01, top_n_labels = 6L) |>
  plt_format(ax = 1L, title = "Differential Expression", xlabel = "log2FC",
    ylabel = "-log10(p)") |>
  plt_scrna_dotplot(clusters, markers, pct, expr, ax = 2L, cmap = "Reds") |>
  plt_format(ax = 2L, title = "PBMC Marker Expression")
}
}
