\name{plt_multivariate}
\alias{plt_qqplot}
\alias{plt_bland_altman}
\alias{plt_chord}
\alias{plt_parallel_coords}
\alias{plt_radar}
\title{Diagnostic and Multivariate Plots (Q-Q, Bland-Altman, Chord, Parallel, Radar)}
\description{
Create diagnostic normality Q-Q plots, paired method-agreement Bland-Altman charts, circular pairwise chord diagrams, parallel coordinates profiles, and multi-axis radar charts.
}
\usage{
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
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{samples}{Numeric vector of sample observations or model residuals.}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{show_ci}{Logical; draw pointwise confidence envelope.}
\item{ci_level}{Confidence level in \code{(0, 1)} (default \code{0.95}).}
\item{m1}{Numeric vector of measurements from method 1.}
\item{m2}{Paired numeric vector of measurements from method 2.}
\item{loa_sd}{Limits-of-agreement multiplier (default \code{1.96}).}
\item{show_band}{Logical; shade limits-of-agreement band.}
\item{mat}{Square numeric \code{n x n} non-negative flow matrix.}
\item{labels}{Optional character vector of sector labels (defaults to \code{rownames(mat)}).}
\item{gap_deg}{Angular gap in degrees between chord arcs (\code{-1} for default \code{1.2}).}
\item{alpha}{Opacity of interior chord ribbons (\code{0} for default).}
\item{data}{Numeric matrix or data.frame (\code{n_rows x n_cols}).}
\item{columns}{Optional character vector of column names (defaults to \code{colnames(data)}).}
\item{group_ids}{Optional 1-based integer group IDs per row (or factor/character grouping vector).}
\item{group_labels}{Optional character vector of legend group labels.}
\item{normalize}{Logical; normalize each column to \code{[0, 1]}.}
\item{curved}{Logical; draw smooth Catmull-Rom curves.}
\item{axes_labels}{Optional character vector of spoke labels (defaults to \code{colnames(mat)}).}
\item{series_labels}{Optional character vector of series legend labels (defaults to \code{rownames(mat)}).}
\item{n_rings}{Number of concentric grid rings (\code{0L} for default \code{4L}).}
\item{circular}{Logical; draw circular rings instead of polygons.}
\item{fill_alpha}{Polygon fill opacity (\code{-1} for default \code{0.24}, \code{0} for outline-only).}
}
\value{
Each function returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
ref_bp <- c(108, 114, 119, 124, 129, 134, 141, 147, 152, 158)
cuff_bp <- c(109.5, 113.2, 120.4, 125.1, 128.0, 135.8, 140.2, 148.6, 151.1, 159.4)
obs <- iris[c(1:10, 51:60, 101:110), 1:4]
species <- iris$Species[c(1:10, 51:60, 101:110)]
fig <- plotato_figure(1L, 2L, width = 8.8, height = 3.8) |>
  plt_bland_altman(cuff_bp, ref_bp, ax = 1L, loa_sd = 1.96, show_band = TRUE) |>
  plt_format(ax = 1L, title = "BP Device Agreement", xlabel = "Mean (mmHg)",
    ylabel = "Diff (mmHg)") |>
  plt_parallel_coords(obs, ax = 2L, group_ids = species, normalize = TRUE,
    curved = TRUE) |>
  plt_format(ax = 2L, title = "Iris Morphological Profiles",
    ylabel = "Normalized value")
}
}
