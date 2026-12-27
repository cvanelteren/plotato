\name{plt_bio_upset}
\alias{plt_upset}
\alias{plt_upset_bars}
\alias{plt_upset_matrix}
\alias{plt_upset_set_sizes}
\title{UpSet Set-Intersection Diagrams (Composite and Individual Panels)}
\description{
Visualize multi-set overlaps with synchronized intersection cardinality bars, connected set-membership dot matrices, and horizontal per-set totals, either together via \code{plt_upset()} or per panel for custom layouts.
}
\usage{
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
}
\arguments{
\item{fig}{A \code{plotato_figure} object with at least 3 subplots.}
\item{set_names}{Character vector of ordered set names (up to 53 sets for matrix input).}
\item{masks}{Numeric vector of integer bitmasks, or logical/numeric \code{n_items x n_sets} indicator matrix/data.frame.}
\item{ax_bars}{1-based subplot index for the intersection bars panel.}
\item{ax_matrix}{1-based subplot index for the dot-matrix panel.}
\item{ax_set_sizes}{1-based subplot index for the horizontal set-sizes panel.}
\item{sort_by}{Intersection sort order (\code{"frequency"}, \code{"degree"}, or \code{"degree_desc"}).}
\item{min_count}{Minimum intersection size to display.}
\item{max_intersections}{Maximum number of intersections (\code{0L} for all).}
\item{show_counts}{Logical; display numeric bar count labels.}
\item{ax}{1-based subplot index (default \code{1L}).}
}
\value{
Each UpSet builder returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
assays <- c("RNA-seq DE", "ATAC-seq", "ChIP-seq H3K27ac", "CRISPR Essential")
membership <- matrix(c(
  1, 1, 1, 1,  1, 1, 1, 0,  1, 1, 0, 1,  1, 0, 1, 0,
  1, 0, 0, 1,  0, 1, 1, 0,  0, 1, 0, 0,  1, 1, 0, 0,
  1, 1, 1, 1,  1, 0, 1, 1,  0, 1, 1, 1,  1, 0, 0, 0
), ncol = 4L, byrow = TRUE)
fig <- plotato_figure(2L, 2L, width = 7.6, height = 5.2) |>
  plt_upset(
    assays, membership,
    ax_bars = 2L, ax_matrix = 4L, ax_set_sizes = 3L,
    sort_by = "frequency", min_count = 1L, show_counts = TRUE
  ) |>
  plt_suptitle("Multi-Omics Target Overlap (4 Assays)")
}
}
