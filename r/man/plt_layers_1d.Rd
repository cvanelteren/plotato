\name{plt_layers_1d}
\alias{plt_plot}
\alias{plt_scatter}
\alias{plt_bar}
\alias{plt_hist}
\alias{plt_errorbar}
\alias{plt_fill_between}
\title{Core 1D Plotting Layers (Lines, Scatter, Bars, Histograms, Error Bars, Ribbons)}
\description{
Add foundational 1D scientific visualization layers to any subplot of a \code{plotato_figure}: styled lines, scalar-colormapped scatter clouds, vertical or horizontal bars, histograms, symmetric error bars, and shaded confidence ribbons.
}
\usage{
plt_plot(
  fig,
  x,
  y,
  ax = 1L,
  label = NULL,
  color = NULL,
  linewidth = 0.0,
  linestyle = NULL,
  marker = NULL,
  alpha = 0.0,
  step = NULL
)

plt_scatter(
  fig,
  x,
  y,
  ax = 1L,
  size = 0.0,
  label = NULL,
  color = NULL,
  marker = NULL,
  alpha = 0.0,
  c = NULL,
  cmap = NULL
)

plt_bar(
  fig,
  x,
  height,
  ax = 1L,
  width = 0.0,
  label = NULL,
  color = NULL,
  horizontal = FALSE,
  bottoms = NULL,
  hatch = NULL,
  category_labels = NULL
)

plt_hist(
  fig,
  values,
  ax = 1L,
  bins = 0L,
  density = FALSE,
  label = NULL,
  color = NULL
)

plt_errorbar(
  fig,
  x,
  y,
  yerr = NULL,
  ax = 1L,
  label = NULL,
  color = NULL,
  linewidth = 0.0
)

plt_fill_between(
  fig,
  x,
  y1,
  y2 = NULL,
  ax = 1L,
  label = NULL,
  color = NULL,
  alpha = 0.0
)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{x}{Numeric vector of x coordinates.}
\item{y}{Numeric vector of y coordinates (same length as \code{x}).}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{label}{Optional legend label.}
\item{color}{Optional color string (hex, CSS name, or cycle token like \code{"C0"}).}
\item{linewidth}{Optional line width in points (\code{0} for theme default).}
\item{linestyle}{Optional line style (\code{"-"}, \code{"--"}, \code{"-."}, \code{":"}).}
\item{marker}{Optional marker symbol (\code{"o"}, \code{"s"}, \code{"^"}, etc.).}
\item{alpha}{Optional opacity in \code{(0, 1]}.}
\item{step}{Optional step mode (\code{"pre"}, \code{"post"}, \code{"mid"}).}
\item{size}{Marker area in \code{pt^2} (\code{0} for theme default).}
\item{c}{Optional numeric vector of scalar values mapped through \code{cmap}.}
\item{cmap}{Optional colormap name when \code{c} is provided.}
\item{height}{Numeric vector of bar heights (same length as \code{x}).}
\item{width}{Bar width in data units (\code{0} for default \code{0.8}).}
\item{horizontal}{Logical; draw horizontal bars if \code{TRUE}.}
\item{bottoms}{Optional numeric vector of baseline offsets.}
\item{hatch}{Optional hatch pattern name.}
\item{category_labels}{Optional character vector of category tick labels.}
\item{values}{Numeric vector of sample observations.}
\item{bins}{Integer bin count (\code{0L} for automatic binning).}
\item{density}{Logical; normalize bars to probability density if \code{TRUE}.}
\item{yerr}{Optional numeric vector of symmetric y error half-widths.}
\item{y1}{Numeric vector of upper/first curve values.}
\item{y2}{Optional numeric vector of lower/second curve values (\code{NULL} fills to \code{0}).}
}
\value{
Each layer function returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
t_day <- seq(0, 14, length.out = 80)
mu <- 2.2 * (1.0 - exp(-0.28 * t_day))
ci <- 0.12 + 0.015 * t_day
obs_t <- c(1, 3, 5, 8, 11, 14)
obs_y <- c(0.54, 1.24, 1.65, 1.98, 2.11, 2.18)
obs_err <- c(0.08, 0.10, 0.09, 0.07, 0.08, 0.06)
solvents <- c("Hexane", "Toluene", "THF", "EtOH", "DMSO")
yields <- c(68.4, 74.2, 81.9, 88.5, 92.1)
fig <- plotato_figure(1L, 2L, width = 8.4, height = 3.6) |>
  plt_fill_between(t_day, mu - ci, mu + ci, ax = 1L, color = "#1b6ca8",
    alpha = 0.25, label = "95\% CI") |>
  plt_plot(t_day, mu, ax = 1L, color = "#1b6ca8", linewidth = 1.8,
    label = "Model") |>
  plt_errorbar(obs_t, obs_y, yerr = obs_err, ax = 1L, color = "#c0392b",
    label = "Observed") |>
  plt_format(ax = 1L, title = "Growth Kinetics", xlabel = "Day",
    ylabel = "Biomass (g/L)") |>
  plt_legend(ax = 1L, loc = "lower right") |>
  plt_bar(solvents, yields, ax = 2L, width = 0.65, color = "#1b9e77") |>
  plt_format(ax = 2L, title = "Solvent Screening", xlabel = "Solvent",
    ylabel = "Yield (\%)")
}
}
