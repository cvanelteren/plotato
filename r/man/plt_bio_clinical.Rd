\name{plt_bio_clinical}
\alias{plt_waterfall}
\alias{plt_swimmer}
\alias{plt_oncoprint}
\alias{plt_ramachandran}
\alias{plt_circos_ideogram}
\title{Clinical Oncology and Structural Biology (Waterfall, Swimmer, OncoPrint, Ramachandran, Circos)}
\description{
Generate publication clinical oncology charts (RECIST waterfalls, swimmer timelines, MEMo-sorted OncoPrints), protein backbone Ramachandran diagrams, and circular Circos genomic ideograms.
}
\usage{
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
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{patient_ids}{Character vector of patient identifiers.}
\item{change_pct}{Numeric vector of best percent tumor-size changes.}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{responses}{Optional RECIST category vector (\code{"CR"}, \code{"PR"}, \code{"SD"}, \code{"PD"}).}
\item{sort_descending}{Logical; sort bars descending by change.}
\item{pd_threshold}{Progressive disease threshold (default \code{20}).}
\item{pr_threshold}{Partial response threshold (default \code{-30}).}
\item{show_thresholds}{Logical; draw RECIST threshold lines.}
\item{show_legend}{Logical; show RECIST response legend.}
\item{spec_json}{Character scalar JSON specification containing \code{patients} and timeline options.}
\item{phi}{Numeric vector of backbone phi torsion angles in degrees (\code{[-180, 180]}).}
\item{psi}{Numeric vector of backbone psi torsion angles in degrees matching \code{length(phi)}.}
\item{labels}{Optional character vector of residue names for annotating outliers.}
\item{show_crosshairs}{Logical; draw 0-degree crosshairs.}
\item{show_region_labels}{Logical; label secondary structure regions.}
\item{label_outliers}{Logical; annotate outlier residues.}
}
\value{
Each clinical/structural builder returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
pids <- paste0("PT0", 1:8)
chg <- c(34, 22, 8, -12, -28, -45, -68, -92)
phi <- c(-62, -58, -65, -125, -135, -118, 58, 95)
psi <- c(-44, -41, -47, 132, 145, 128, 42, -120)
res <- c("Ala12", "Leu13", "Val14", "Ile31", "Phe32", "Tyr33", "Gly55", "Asp78")
fig <- plotato_figure(1L, 2L, width = 9.0, height = 4.0) |>
  plt_waterfall(pids, chg, ax = 1L, sort_descending = TRUE,
    show_thresholds = TRUE) |>
  plt_format(ax = 1L, title = "RECIST Tumor Response", xlabel = "Patient",
    ylabel = "Change (\%)") |>
  plt_ramachandran(phi, psi, ax = 2L, labels = res, label_outliers = TRUE) |>
  plt_format(ax = 2L, title = "Cryo-EM Ramachandran", xlabel = "Phi (deg)",
    ylabel = "Psi (deg)")
}
}
