\name{plt_bio_gwas_seq}
\alias{plt_manhattan}
\alias{plt_miami}
\alias{plt_gene_track}
\alias{plt_phylo_tree}
\alias{plt_seqlogo}
\title{Genomics, Phylogenetics, and Motifs (Manhattan, Miami, Gene Track, Phylo, SeqLogo)}
\description{
Visualize genome-wide association scans (Manhattan and mirrored Miami plots), exon-intron Sashimi gene tracks, Newick phylogenetic trees, and Shannon information-content sequence logos.
}
\usage{
plt_manhattan(
  fig,
  chroms,
  positions,
  pvalues,
  ax = 1L,
  genome_wide_p = 5e-8,
  suggestive_p = 1e-5
)

plt_miami(
  fig,
  chroms_top,
  pos_top,
  p_top,
  chroms_bottom,
  pos_bottom,
  p_bottom,
  ax = 1L,
  labels_top = NULL,
  labels_bottom = NULL,
  genome_wide_p = 5e-8,
  suggestive_p = 1e-5,
  top_label = NULL,
  bottom_label = NULL
)

plt_gene_track(fig, spec_json, ax = 1L)

plt_phylo_tree(
  fig,
  newick,
  ax = 1L,
  layout = "rectangular",
  use_branch_lengths = TRUE,
  show_support = TRUE
)

plt_seqlogo(fig, pwm, ax = 1L, alphabet = "dna", sample_size = 0L)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{chroms}{Character vector of chromosome labels (e.g. \code{"1"}, \code{"2"}, \code{"X"}).}
\item{positions}{Numeric vector of genomic base-pair positions.}
\item{pvalues}{Numeric vector of association p-values in \code{(0, 1]}.}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{genome_wide_p}{Genome-wide significance threshold (default \code{5e-8}).}
\item{suggestive_p}{Suggestive significance threshold (default \code{1e-5}).}
\item{chroms_top}{Character vector of upper-track chromosomes.}
\item{pos_top}{Numeric vector of upper-track base-pair positions.}
\item{p_top}{Numeric vector of upper-track p-values.}
\item{chroms_bottom}{Character vector of lower-track chromosomes.}
\item{pos_bottom}{Numeric vector of lower-track base-pair positions.}
\item{p_bottom}{Numeric vector of lower-track p-values.}
\item{labels_top}{Optional variant labels for the upper track.}
\item{labels_bottom}{Optional variant labels for the lower track.}
\item{top_label}{Optional trait label for the upper half.}
\item{bottom_label}{Optional trait label for the lower half.}
\item{spec_json}{Character scalar JSON specification containing \code{name}, \code{strand}, \code{exons}, and optional \code{coverage}/\code{junctions}.}
\item{newick}{Newick phylogenetic tree string.}
\item{layout}{Tree layout (\code{"rectangular"}, \code{"slanted"}, or \code{"circular"}).}
\item{use_branch_lengths}{Logical; scale edges by branch lengths.}
\item{show_support}{Logical; show bootstrap/support node labels.}
\item{pwm}{Numeric position weight matrix (\code{n_positions x K}).}
\item{alphabet}{Sequence alphabet (\code{"dna"}, \code{"rna"}, or \code{"protein"}).}
\item{sample_size}{Optional sample size for small-sample correction (\code{0L} omits).}
}
\value{
Each genomics/sequence builder returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
chroms <- c(rep("1", 20L), rep("2", 20L), rep("3", 20L))
pos <- rep(seq(1e6, 20e6, by = 1e6), 3L)
pvals <- rep(0.18, 60L)
pvals[c(12L, 34L, 51L)] <- c(2e-9, 8e-7, 4e-10)
nwk <- "((Human:0.06,Chimp:0.07)99:0.12,(Gorilla:0.10,Orangutan:0.18)95:0.09);"
pwm <- matrix(c(
  0.05, 0.05, 0.05, 0.85,  0.88, 0.04, 0.04, 0.04,
  0.05, 0.05, 0.05, 0.85,  0.90, 0.03, 0.03, 0.04
), nrow = 4L, byrow = TRUE)
fig <- plotato_figure(1L, 3L, width = 10.5, height = 3.5) |>
  plt_manhattan(chroms, pos, pvals, ax = 1L) |>
  plt_format(ax = 1L, title = "GWAS Scan", xlabel = "Chromosome",
    ylabel = "-log10(p)") |>
  plt_phylo_tree(nwk, ax = 2L, layout = "rectangular", show_support = TRUE) |>
  plt_format(ax = 2L, title = "Primate Phylogeny") |>
  plt_seqlogo(pwm, ax = 3L, alphabet = "dna", sample_size = 120L) |>
  plt_format(ax = 3L, title = "TATA Core Motif", xlabel = "Position",
    ylabel = "Bits")
}
}
