\name{plt_beeswarm}
\alias{plt_beeswarm}
\alias{plt_boxplot}
\alias{plt_violin}
\alias{plt_raincloud}
\alias{plt_ridgeline}
\alias{plt_treemap}
\alias{plt_sankey}
\alias{plt_quiver}
\alias{plt_streamplot}
\alias{plt_qqplot}
\alias{plt_bland_altman}
\alias{plt_chord}
\alias{plt_parallel_coords}
\alias{plt_radar}
\alias{plt_welch_ttest}
\alias{plt_mann_whitney_u}
\alias{plt_stat_bracket}
\alias{plt_cluster_order}
\alias{plt_dendrogram}
\title{Distribution, Statistical, Flow, and Multivariate Plots}
\description{
Pipe-friendly wrappers for beeswarm, grouped boxplot, grouped violin, raincloud,
ridgeline, treemap, Sankey, curved quiver / streamplot, Q-Q, Bland-Altman,
chord, parallel coordinates, radar, hypothesis test helpers, statistical
significance brackets, and hierarchical clustering dendrograms.
}
\usage{
plt_beeswarm(
  fig,
  groups,
  ax = 1L,
  labels = NULL,
  max_width = 0.0,
  marker_size = 0.0,
  horizontal = FALSE
)

plt_boxplot(
  fig,
  groups,
  ax = 1L,
  category_labels = NULL,
  hue_labels = NULL,
  group_width = 0.0,
  horizontal = FALSE
)

plt_violin(
  fig,
  groups,
  ax = 1L,
  category_labels = NULL,
  hue_labels = NULL,
  group_width = 0.0,
  horizontal = FALSE
)

plt_raincloud(
  fig,
  groups,
  ax = 1L,
  labels = NULL,
  horizontal = FALSE,
  width = 0.0,
  show_box = TRUE,
  show_means = TRUE,
  show_rain = TRUE
)

plt_ridgeline(
  fig,
  groups,
  ax = 1L,
  labels = NULL,
  overlap = 0.0,
  bandwidth = 0.0,
  show_medians = TRUE,
  cmap = NULL
)

plt_treemap(
  fig,
  values,
  labels = NULL,
  ax = 1L,
  pad = -1.0,
  show_values = TRUE
)

plt_sankey(
  fig,
  sources,
  targets,
  values,
  ax = 1L,
  node_width = 0.0,
  node_pad = -1.0,
  flow_alpha = 0.0,
  show_values = TRUE
)

plt_quiver(fig, x, y, u, v, ax = 1L, density = 0.0, cmap = NULL)

plt_streamplot(fig, x, y, u, v, ax = 1L, density = 1.5, cmap = NULL)

plt_qqplot(fig, samples, ax = 1L, show_ci = TRUE, ci_level = 0.95)

plt_bland_altman(fig, m1, m2, ax = 1L, loa_sd = 1.96, show_band = TRUE)

plt_chord(fig, mat, labels = NULL, ax = 1L, gap_deg = -1.0, alpha = 0.0)

plt_parallel_coords(
  fig,
  data,
  ax = 1L,
  columns = NULL,
  group_ids = NULL,
  group_labels = NULL,
  normalize = TRUE,
  curved = FALSE
)

plt_radar(
  fig,
  mat,
  axes_labels = NULL,
  series_labels = NULL,
  ax = 1L,
  n_rings = 0L,
  circular = FALSE,
  fill_alpha = -1.0
)

plt_welch_ttest(a, b)

plt_mann_whitney_u(a, b)

plt_stat_bracket(
  fig,
  x1,
  x2,
  ax = 1L,
  y = NaN,
  label = NULL,
  pvalue = NaN
)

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
\item{fig}{A \code{plotato_figure} object.}
\item{groups}{List of numeric vectors (or nested hue-by-category list for \code{plt_boxplot}/\code{plt_violin}).}
\item{ax}{1-based integer subplot index (default \code{1L}).}
\item{labels}{Optional character vector of group/item labels.}
\item{max_width}{Maximum swarm width (\code{0} for default).}
\item{marker_size}{Marker area in \code{pt^2} (\code{0} for default).}
\item{horizontal}{Logical; draw horizontally when \code{TRUE}.}
\item{category_labels}{Optional character vector of category tick labels.}
\item{hue_labels}{Optional character vector of hue legend labels.}
\item{group_width}{Dodged group width (\code{0} for default).}
\item{width}{Raincloud width (\code{0} for default).}
\item{show_box}{Logical; draw quartile box overlay.}
\item{show_means}{Logical; draw group means.}
\item{show_rain}{Logical; draw beeswarm rain points.}
\item{overlap}{Vertical ridge overlap ratio (\code{0} for default).}
\item{bandwidth}{KDE bandwidth (\code{0} for automatic Silverman bandwidth).}
\item{show_medians}{Logical; draw vertical median ticks.}
\item{cmap}{Optional colormap name.}
\item{values}{Numeric vector of positive item values or edge flows.}
\item{pad}{Inter-tile gap (\code{-1} for default).}
\item{show_values}{Logical; display numeric values.}
\item{sources, targets}{Character vectors of Sankey edge endpoints.}
\item{node_width}{Sankey node rectangle width (\code{0} for default).}
\item{node_pad}{Sankey vertical node padding (\code{-1} for default).}
\item{flow_alpha}{Sankey flow ribbon opacity (\code{0} for default).}
\item{x, y}{Grid coordinate vectors (or bracket y-height for \code{plt_stat_bracket}).}
\item{u, v}{Numeric 2D matrices of vector field components.}
\item{density}{Streamline seed density (\code{0} for default).}
\item{samples}{Numeric vector of observations for Q-Q plot.}
\item{show_ci}{Logical; draw pointwise confidence envelope.}
\item{ci_level}{Confidence level in \code{(0, 1)}.}
\item{m1, m2}{Paired numeric measurement vectors for Bland-Altman plot.}
\item{loa_sd}{Limits-of-agreement multiplier (default \code{1.96}).}
\item{show_band}{Logical; shade limits-of-agreement band.}
\item{mat}{Numeric matrix for chord, radar, clustering, or dendrogram.}
\item{gap_deg}{Angular gap in degrees (\code{-1} for default).}
\item{alpha}{Opacity in \code{(0, 1]}.}
\item{data}{Numeric matrix or data frame for parallel coordinates.}
\item{columns}{Optional column names.}
\item{group_ids}{Optional 1-based integer, character, or factor row group identifiers.}
\item{group_labels}{Optional legend labels for row groups.}
\item{normalize}{Logical; normalize columns to \code{[0, 1]}.}
\item{curved}{Logical; draw smooth Catmull-Rom curves.}
\item{axes_labels}{Optional spoke labels for radar chart.}
\item{series_labels}{Optional series legend labels for radar chart.}
\item{n_rings}{Number of concentric rings (\code{0L} for default).}
\item{circular}{Logical; draw circular rings.}
\item{fill_alpha}{Polygon fill opacity (\code{-1} for default, \code{0} for outline-only).}
\item{a, b}{Numeric sample vectors for two-sample hypothesis tests.}
\item{x1, x2}{Bracket x endpoints.}
\item{label}{Optional custom bracket label.}
\item{pvalue}{Optional p-value formatted automatically when \code{label} is \code{NULL}.}
\item{metric}{Distance metric (\code{"euclidean"}, \code{"correlation"}, \code{"cosine"}, \code{"manhattan"}).}
\item{method}{Linkage method (\code{"average"}, \code{"single"}, \code{"complete"}, \code{"ward"}).}
\item{orientation}{Dendrogram orientation (\code{"top"}, \code{"bottom"}, \code{"left"}, \code{"right"}).}
\item{color}{Optional line color string.}
\item{linewidth}{Optional line width in points (\code{0} for default).}
}
\value{
Plotting functions return the modified \code{plotato_figure} invisibly
(\code{plt_dendrogram()} attaches the 1-based leaf order in \code{attr(fig, "dendrogram_order")}).
\code{plt_welch_ttest()} and \code{plt_mann_whitney_u()} return numeric p-values.
\code{plt_cluster_order()} returns a 1-based integer leaf permutation vector.
}
\examples{
\dontrun{
fig <- plotato_figure() |>
  plt_boxplot(list(A = c(1, 2, 3, 4), B = c(2, 4, 5, 7)))
}
}
