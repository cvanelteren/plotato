\name{plt_distributions}
\alias{plt_beeswarm}
\alias{plt_boxplot}
\alias{plt_violin}
\alias{plt_raincloud}
\alias{plt_ridgeline}
\title{Statistical Distribution Plots (Beeswarm, Boxplot, Violin, Raincloud, Ridgeline)}
\description{
Compare sample distributions across groups and hue cohorts using deterministic beeswarms, dodged multi-hue boxplots and violins, composite raincloud plots, and stacked overlapping KDE ridgeline charts.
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
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{groups}{Named or unnamed list of numeric sample vectors (or a single numeric vector).}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{labels}{Optional character vector of group labels.}
\item{max_width}{Maximum swarm width (\code{0} for default \code{0.72}).}
\item{marker_size}{Marker area in \code{pt^2} (\code{0} for default).}
\item{horizontal}{Logical; draw horizontally when \code{TRUE}.}
\item{category_labels}{Optional character vector of category tick labels.}
\item{hue_labels}{Optional character vector of hue legend labels.}
\item{group_width}{Dodged group width (\code{0} for default).}
\item{width}{Cloud width (\code{0} for default \code{0.38}).}
\item{show_box}{Logical; draw quartile box overlay.}
\item{show_means}{Logical; draw group means.}
\item{show_rain}{Logical; draw beeswarm rain points.}
\item{overlap}{Vertical ridge overlap ratio (\code{0} for default \code{1.5}).}
\item{bandwidth}{KDE bandwidth (\code{0} for Silverman auto-bandwidth).}
\item{show_medians}{Logical; draw vertical median ticks.}
\item{cmap}{Optional colormap name.}
}
\value{
Each distribution builder returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
idx <- seq_len(36)
rt <- list(
  Baseline = 210 + 18 * sin(idx) + 6 * cos(2.3 * idx),
  SleepDeprived = 245 + 22 * sin(idx + 0.5) + 8 * cos(1.7 * idx),
  Caffeine = 192 + 14 * sin(idx + 1.1) + 5 * cos(2.1 * idx)
)
cohorts <- list(
  WildType = list(Alpine = c(4.1, 4.5, 4.8, 5.2, 5.6),
    Boreal = c(6.2, 6.7, 7.0, 7.4, 7.8)),
  Knockout = list(Alpine = c(3.4, 3.8, 4.0, 4.3, 4.6),
    Boreal = c(5.1, 5.5, 5.9, 6.2, 6.6))
)
fig <- plotato_figure(1L, 2L, width = 8.6, height = 3.8) |>
  plt_raincloud(rt, ax = 1L, horizontal = TRUE, show_means = TRUE) |>
  plt_format(ax = 1L, title = "Visual Reaction Time", xlabel = "Time (ms)",
    ylabel = "Condition") |>
  plt_boxplot(cohorts, ax = 2L) |>
  plt_format(ax = 2L, title = "Soil Respiration", xlabel = "Biome",
    ylabel = "Flux (umol/m^2/s)") |>
  plt_legend(ax = 2L, loc = "upper left")
}
}
