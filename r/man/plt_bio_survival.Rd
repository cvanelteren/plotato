\name{plt_bio_survival}
\alias{plt_kaplan_meier}
\alias{plt_risk_table}
\alias{plt_dose_response}
\title{Survival Analysis and Pharmacology (Kaplan-Meier, Risk Table, Dose-Response)}
\description{
Compute and plot Kaplan-Meier survival curves with Greenwood confidence bands and log-rank p-values, paired number-at-risk tables, and 4-parameter logistic (4PL) Hill dose-response regressions with IC50 annotations.
}
\usage{
plt_kaplan_meier(
  fig,
  times,
  events = NULL,
  group = NULL,
  ax = 1L,
  show_ci = TRUE,
  show_censors = TRUE,
  show_median = TRUE,
  show_pvalue = TRUE
)

plt_risk_table(fig, group_names, eval_times, counts, ax = 1L, colors = NULL)

plt_dose_response(
  fig,
  doses,
  responses,
  group = NULL,
  ax = 1L,
  show_ic50 = TRUE,
  show_replicates = TRUE
)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{times}{Numeric vector of survival times (or named list of \code{list(time=..., event=...)} groups).}
\item{events}{Optional integer/logical event indicators (\code{1} = event, \code{0} = censored).}
\item{group}{Optional grouping factor/character vector matching \code{times}.}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{show_ci}{Logical; draw Greenwood confidence intervals.}
\item{show_censors}{Logical; draw censor tick marks.}
\item{show_median}{Logical; draw median survival guides.}
\item{show_pvalue}{Logical; display log-rank p-value badge.}
\item{group_names}{Character vector of survival group names.}
\item{eval_times}{Numeric vector of evaluation timepoints.}
\item{counts}{Numeric/integer matrix (\code{length(group_names) x length(eval_times)}).}
\item{colors}{Optional character vector of per-group colors.}
\item{doses}{Numeric vector of positive concentrations/doses.}
\item{responses}{Numeric vector of measured responses matching \code{length(doses)}.}
\item{show_ic50}{Logical; annotate fitted IC50/EC50 values.}
\item{show_replicates}{Logical; plot individual replicate points.}
}
\value{
Each survival/pharmacology builder returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
times <- c(2.0, 4.5, 6.0, 8.2, 10.5, 12.0, 3.5, 7.0, 11.0, 14.5, 18.0, 21.0)
events <- c(1L, 1L, 0L, 1L, 1L, 0L, 1L, 0L, 1L, 0L, 1L, 0L)
arm <- c(rep("Standard", 6L), rep("Targeted", 6L))
doses <- rep(c(1e-3, 1e-2, 1e-1, 1, 10, 100), 2L)
viab <- c(98, 94, 76, 32, 9, 4, 99, 97, 89, 61, 21, 7)
cmpd <- c(rep("Lead A", 6L), rep("Analog B", 6L))
fig <- plotato_figure(1L, 2L, width = 9.0, height = 3.8) |>
  plt_kaplan_meier(times, events, group = arm, ax = 1L, show_ci = TRUE,
    show_pvalue = TRUE) |>
  plt_format(ax = 1L, title = "Progression-Free Survival", xlabel = "Months",
    ylabel = "Survival") |>
  plt_dose_response(doses, viab, group = cmpd, ax = 2L, show_ic50 = TRUE) |>
  plt_format(ax = 2L, title = "Kinase Inhibition (4PL)", xlabel = "Dose (uM)",
    ylabel = "Viability (\%)")
}
}
