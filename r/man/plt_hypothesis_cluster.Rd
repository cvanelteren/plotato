\name{plt_hypothesis_cluster}
\alias{plt_welch_ttest}
\alias{plt_mann_whitney_u}
\alias{plt_stat_bracket}
\alias{plt_cluster_order}
\alias{plt_dendrogram}
\title{Two-Sample Hypothesis Tests, Significance Brackets, and Hierarchical Clustering}
\description{
Compute fast pure-Rust Welch's t-test and Mann-Whitney U p-values, annotate plots with automatic significance brackets, and compute agglomerative hierarchical clustering leaf orders and dendrograms.
}
\usage{
plt_welch_ttest(a, b)

plt_mann_whitney_u(a, b)

plt_stat_bracket(fig, x1, x2, ax = 1L, y = NaN, label = NULL, pvalue = NaN)

plt_cluster_order(mat, metric = "euclidean", method = "average")

plt_dendrogram(
  fig,
  mat,
  ax = 1L,
  metric = "euclidean",
  method = "average",
  orientation = "top",
  color = NULL,
  linewidth = 0.0
)
}
\arguments{
\item{a}{First numeric sample vector.}
\item{b}{Second numeric sample vector.}
\item{fig}{A \code{plotato_figure} object.}
\item{x1}{Left bracket x-axis endpoint.}
\item{x2}{Right bracket x-axis endpoint.}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{y}{Optional bracket y-height (\code{NaN} for auto-stacking).}
\item{label}{Optional custom bracket text overriding star formatting.}
\item{pvalue}{Optional p-value formatted automatically when \code{label} is \code{NULL}.}
\item{mat}{Numeric feature matrix (\code{n_rows x n_cols}).}
\item{metric}{Distance metric (\code{"euclidean"}, \code{"correlation"}, \code{"cosine"}, \code{"manhattan"}).}
\item{method}{Linkage method (\code{"average"}, \code{"single"}, \code{"complete"}, \code{"ward"}).}
\item{orientation}{Dendrogram orientation (\code{"top"}, \code{"bottom"}, \code{"left"}, \code{"right"}).}
\item{color}{Optional branch color string.}
\item{linewidth}{Optional branch line width in points (\code{0} for default).}
}
\value{
\code{plt_welch_ttest()} and \code{plt_mann_whitney_u()} return numeric two-sided p-values. \code{plt_cluster_order()} returns a 1-based integer leaf permutation. \code{plt_stat_bracket()} and \code{plt_dendrogram()} return the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
ctrl <- c(10.2, 10.8, 11.1, 10.5, 11.4, 10.9, 10.7)
treated <- c(13.1, 13.8, 14.2, 12.9, 13.6, 14.0, 13.5)
pval <- plt_welch_ttest(ctrl, treated)
expr <- matrix(c(2.1, 1.9, -1.2, -1.0, -1.4, -1.1, 2.0, 1.8, 1.8, 2.2, -1.1,
  -1.3), nrow = 3L, byrow = TRUE)
leaf_ord <- plt_cluster_order(expr, metric = "euclidean", method = "ward")
fig <- plotato_figure(1L, 2L, width = 8.4, height = 3.6) |>
  plt_beeswarm(list(Control = ctrl, Treated = treated), ax = 1L) |>
  plt_stat_bracket(0, 1, ax = 1L, pvalue = pval) |>
  plt_format(ax = 1L, title = "Biomarker Response", ylabel = "Signal (AU)") |>
  plt_dendrogram(expr, ax = 2L, metric = "euclidean", method = "ward",
    orientation = "top") |>
  plt_format(ax = 2L, title = "Sample Linkage Tree", ylabel = "Ward distance")
}
}
