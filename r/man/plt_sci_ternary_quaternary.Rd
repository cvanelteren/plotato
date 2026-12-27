\name{plt_sci_ternary_quaternary}
\alias{plt_ternary}
\alias{plt_ternary_scatter}
\alias{plt_quaternary_frame}
\alias{plt_quaternary_scatter}
\alias{plt_quaternary_line}
\title{Compositional Coordinate Systems: Ternary Simplexes and Quaternary Tetrahedra}
\description{
Plot three-component barycentric compositions on equilateral ternary diagrams and four-component mixtures inside orthographic 3D-projected quaternary tetrahedra.
}
\usage{
plt_ternary(
  fig,
  ax = 1L,
  scale = 1.0,
  nticks = 5L,
  tlabel = NULL,
  llabel = NULL,
  rlabel = NULL
)

plt_ternary_scatter(fig, t, l, r, ax = 1L, color = NULL, size = 0.0)

plt_quaternary_frame(
  fig,
  ax = 1L,
  azim_deg = 35.0,
  elev_deg = 22.0,
  label_a = "A",
  label_b = "B",
  label_c = "C",
  label_d = "D"
)

plt_quaternary_scatter(
  fig,
  a,
  b,
  c,
  d,
  ax = 1L,
  azim_deg = 35.0,
  elev_deg = 22.0,
  color = NULL,
  marker_size = 0.0,
  label = NULL
)

plt_quaternary_line(
  fig,
  a,
  b,
  c,
  d,
  ax = 1L,
  azim_deg = 35.0,
  elev_deg = 22.0,
  color = NULL,
  linewidth = 0.0,
  label = NULL
)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{scale}{Ternary sum scale (\code{1.0} for fractions or \code{100.0} for percent).}
\item{nticks}{Number of ternary grid ticks (\code{5L} default).}
\item{tlabel}{Optional top vertex component label.}
\item{llabel}{Optional bottom-left vertex component label.}
\item{rlabel}{Optional bottom-right vertex component label.}
\item{t}{Top vertex component coordinate vector.}
\item{l}{Bottom-left vertex component coordinate vector matching \code{length(t)}.}
\item{r}{Bottom-right vertex component coordinate vector matching \code{length(t)}.}
\item{color}{Optional marker color string.}
\item{size}{Marker area in \code{pt^2} (\code{0} for default).}
\item{azim_deg}{3D camera azimuth angle in degrees (default \code{35}).}
\item{elev_deg}{3D camera elevation angle in degrees (default \code{22}).}
\item{label_a}{First tetrahedron vertex label.}
\item{label_b}{Second tetrahedron vertex label.}
\item{label_c}{Third tetrahedron vertex label.}
\item{label_d}{Fourth tetrahedron vertex label.}
\item{a}{First component composition vector.}
\item{b}{Second component composition vector matching \code{length(a)}.}
\item{c}{Third component composition vector matching \code{length(a)}.}
\item{d}{Fourth component composition vector matching \code{length(a)}.}
\item{marker_size}{Marker area in \code{pt^2} (\code{0} for default).}
\item{label}{Optional legend label.}
\item{linewidth}{Line width in points (\code{0} for default).}
}
\value{
Each compositional plot builder returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
sand <- c(0.65, 0.45, 0.30, 0.20, 0.52)
silt <- c(0.20, 0.35, 0.45, 0.30, 0.28)
clay <- c(0.15, 0.20, 0.25, 0.50, 0.20)
s <- seq(0, 1, length.out = 20)
fig <- plotato_figure(1L, 2L, width = 8.8, height = 4.2) |>
  plt_ternary(ax = 1L, scale = 1.0, tlabel = "Sand", llabel = "Silt",
    rlabel = "Clay") |>
  plt_ternary_scatter(sand, silt, clay, ax = 1L, color = "#d95f02", size = 46) |>
  plt_format(ax = 1L, title = "USDA Soil Texture") |>
  plt_quaternary_frame(ax = 2L, label_a = "SiO2", label_b = "Al2O3",
    label_c = "CaO", label_d = "MgO") |>
  plt_quaternary_line(0.6 - 0.3 * s, 0.2 + 0.2 * s, 0.1 + 0.1 * s, rep(0.1, 20L),
    ax = 2L, color = "#1b6ca8") |>
  plt_format(ax = 2L, title = "Quaternary Melt Path")
}
}
