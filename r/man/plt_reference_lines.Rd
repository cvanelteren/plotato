\name{plt_reference_lines}
\alias{plt_axhline}
\alias{plt_axvline}
\alias{plt_annotate}
\title{Horizontal/Vertical Reference Lines and Data-Coordinate Annotations}
\description{
Overlay threshold or event reference lines spanning an axes box with \code{plt_axhline()} and \code{plt_axvline()}, and place styled text callouts at data coordinates with \code{plt_annotate()}.
}
\usage{
plt_axhline(
  fig,
  y,
  ax = 1L,
  xmin = 0.0,
  xmax = 1.0,
  color = "#666666",
  linewidth = 1.0,
  linestyle = "--",
  alpha = 1.0,
  label = NULL
)

plt_axvline(
  fig,
  x,
  ax = 1L,
  ymin = 0.0,
  ymax = 1.0,
  color = "#666666",
  linewidth = 1.0,
  linestyle = "--",
  alpha = 1.0,
  label = NULL
)

plt_annotate(fig, text, x, y, ax = 1L, fontsize = 0.0, color = NULL)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{y}{Data y-coordinate for the horizontal reference line.}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{xmin}{Lower axes-fraction x bound in \code{[0, 1]}.}
\item{xmax}{Upper axes-fraction x bound in \code{[0, 1]}.}
\item{color}{Line color string (hex or R color name).}
\item{linewidth}{Line width in points.}
\item{linestyle}{Line style (\code{"-"}, \code{"--"}, \code{":"}, \code{"-."}).}
\item{alpha}{Line opacity in \code{(0, 1]}.}
\item{label}{Optional legend label.}
\item{x}{Data x-coordinate for the vertical reference line.}
\item{ymin}{Lower axes-fraction y bound in \code{[0, 1]}.}
\item{ymax}{Upper axes-fraction y bound in \code{[0, 1]}.}
\item{text}{Annotation string.}
\item{fontsize}{Font size in points (\code{0} for theme default).}
}
\value{
Each annotation function returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
t_sec <- seq(-2, 10, length.out = 120)
response <- ifelse(t_sec < 0, 0.04, 1.0 - exp(-0.45 * t_sec))
fig <- plotato_figure(width = 6.0, height = 3.5) |>
  plt_plot(t_sec, response, color = "#1b6ca8", linewidth = 1.8,
    label = "Evoked trace") |>
  plt_axvline(0.0, color = "#d95f02", linestyle = "--", linewidth = 1.2,
    label = "Stimulus onset") |>
  plt_axhline(0.90, color = "#1b9e77", linestyle = ":", linewidth = 1.2,
    label = "90\% plateau") |>
  plt_annotate("t90 = 5.1 s", x = 5.4, y = 0.82, fontsize = 9.5,
    color = "#1b9e77") |>
  plt_format(title = "Step-Response Kinetics", xlabel = "Time (s)",
    ylabel = "Normalized signal") |>
  plt_legend(loc = "lower right")
}
}
