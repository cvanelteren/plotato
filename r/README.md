# plotato for R

Idiomatic R bindings for [Plotato](https://github.com/cvanelteren/plotato), a pure-Rust scientific plotting engine with native vector (`SVG`, `PDF`), raster (`PNG`, lossless `TIFF`), and interactive `HTML` output.

This package wraps Plotato's complete C99 ABI (`libplotato_ffi`, 144 wrapped FFI exports) with a pipe-friendly R API designed for R 4.1+ (`|>`), headless servers, R-universe binary builds, and CRAN packaging.

## Features

- **Core & 2D scientific layers**: `plotato_figure()`, `plt_plot()`, `plt_scatter()`, `plt_bar()`, `plt_hist()`, `plt_heatmap()`, `plt_imshow()`, `plt_pcolormesh()`, `plt_errorbar()`, `plt_fill_between()`, `plt_contour()`, `plt_contourf()`, `plt_axhline()`, `plt_axvline()`, `plt_annotate()`, `plt_adjust_text()`, `plt_card()`, `plt_format()`, `plt_date_format()`, `plt_legend()`, `plt_colorbar()`, `plt_series_colorbar()`, and `plt_save()`.
- **Patchwork composition & broken axes**: `fig1 | fig2`, `fig1 / fig2`, `plt_compose()`, `plt_compose_grid()`, `plt_compose_h()`, `plt_compose_v()`, `plt_axes_at_cell()`, and `plt_broken_axes()`.
- **Declarative grammar & `FacetGrid` over R `data.frame`s**: `plt_grammar()`, `plt_geom_point()`, `plt_geom_line()`, `plt_geom_bar()`, `plt_geom_area()`, `plt_geom_ribbon()`, `plt_geom_hist()`, `plt_geom_box()`, `plt_geom_violin()`, `plt_geom_smooth()`, `plt_geom_hline()`, `plt_geom_vline()`, `plt_facet_wrap()`, `plt_facet_grid()`, `plt_grammar_build()`, and `plt_render_grammar()`.
- **Streaming telemetry ring buffers**: `plt_stream_plot()`, `plt_stream_line()`, `plt_stream_push()`, `plt_stream_push_batch()`, `plt_stream_sync()`, `plt_stream_delta_json()`, and `plt_stream_clear()`.
- **Statistics, distributions, datashader & dynamics**: `plt_boxplot()`, `plt_violin()`, `plt_beeswarm()`, `plt_raincloud()`, `plt_ridgeline()`, `plt_treemap()`, `plt_sankey()`, `plt_quiver()`, `plt_streamplot()`, `plt_hexbin()`, `plt_qqplot()`, `plt_bland_altman()`, `plt_chord()`, `plt_parallel_coords()`, `plt_radar()`, `plt_welch_ttest()`, `plt_mann_whitney_u()`, `plt_stat_bracket()`, `plt_cluster_order()`, `plt_dendrogram()`, `plt_datashade()`, `plt_datashade_lines()`, `plt_datashade_categorical()`, `plt_fixed_points()`, `plt_bifurcation()`, and `plt_trajectory()`.
- **Geographic projections & cartography**: 51 built-in projections via `plt_geo_axes()`, `plt_basemap()`, `plt_choropleth()`, `plt_geojson()`, `plt_geo_raster()`, `plt_geo_scatter()`, `plt_geo_line()`, `plt_geo_contourf()`, `plt_geo_barbs()`, `plt_hillshade()`, `plt_great_circle()`, `plt_tissot()`, `plt_north_arrow()`, and `plt_geo_scalebar()`.
- **Bioinformatics, clinical, chemistry & scientific projections**: `plt_volcano()`, `plt_forest()`, `plt_kaplan_meier()`, `plt_risk_table()`, `plt_dose_response()`, `plt_manhattan()`, `plt_miami()`, `plt_scrna_dotplot()`, `plt_upset()`, `plt_gene_track()`, `plt_phylo_tree()`, `plt_seqlogo()`, `plt_waterfall()`, `plt_swimmer()`, `plt_oncoprint()`, `plt_ramachandran()`, `plt_circos_ideogram()`, `plt_cytometry_gate()`, `plt_ternary()`, `plt_stereonet_grid()`, `plt_ipf_triangle()`, `plt_smith_grid()`, `plt_skewt_grid()`, `plt_poincare_grid()`, `plt_quaternary_frame()`, `plt_energy_diagram()`, `plt_nmr_spectrum()`, `plt_ir_spectrum()`, `plt_ms_mirror()`, `plt_cyclic_voltammetry()`, `plt_nyquist()`, `plt_bode_magnitude()`, `plt_bode_phase()`, `plt_arrhenius()`, `plt_tie_line()`, and `plt_molecule2d()`.
- **Publication QA & slim headless CPU builds**: `plt_journal_preset()`, `plt_check()`, `plt_to_cvd_png()`, `plt_simulate_cvd_rgb()`, and zero-GPU `--no-default-features` native builds.

## Installation

### From R-universe (prebuilt binaries for Linux, macOS, and Windows)

```r
install.packages(
  "plotato",
  repos = c("https://cvanelteren.r-universe.dev", "https://cloud.r-project.org")
)
```

### From a local checkout of the Plotato repository

Build the slim CPU-only C99 shared library (or let `configure` build it automatically if `cargo` is on `PATH`):

```sh
cargo build --release --no-default-features -p plotato-ffi
PLOTATO_LIB_DIR="$(pwd)/target/release" R CMD INSTALL r
```

To bundle `libplotato_ffi` into the installed R package with a relocatable rpath (as done on R-universe), set `PLOTATO_R_BUNDLE_LIB=1`.

### Using a prebuilt or system `libplotato_ffi`

If `libplotato_ffi` is installed via system packages (`pkg-config`) or unpacked into a custom directory:

```sh
PLOTATO_LIB_DIR=/path/to/lib PLOTATO_INCLUDE_DIR=/path/to/include R CMD INSTALL r
```

## Quick Start

```r
library(plotato)

x <- seq(0, 2 * pi, length.out = 100)

p1 <- plotato_figure(width = 4.0, height = 3.2, dpi = 150) |>
  plt_theme("publication") |>
  plt_plot(x, sin(x), label = "sin(x)", color = "#1d4e89", linewidth = 1.6) |>
  plt_axhline(0.0, linestyle = "--") |>
  plt_format(title = "Wave", xlabel = "Angle (rad)", ylabel = "Amplitude", grid = TRUE) |>
  plt_legend(loc = "upper right")

p2 <- plt_grammar(iris, x = "Sepal.Length", y = "Petal.Length", color = "Species") |>
  plt_geom_point() |>
  plt_geom_smooth(method = "ols") |>
  plt_grammar_labs(title = "Iris Grammar") |>
  plt_grammar_build()

plt_save(p1 | p2, "demo.svg")
```

## Running Tests & Checks

```sh
PLOTATO_LIB_DIR="$(pwd)/target/release" R CMD check --no-manual r
```
