# plotato for R

Idiomatic R bindings for [Plotato](https://github.com/cvanelteren/plotato), a pure-Rust scientific plotting engine with native vector (`SVG`, `PDF`), raster (`PNG`), and interactive `HTML` output.

This package wraps Plotato's C99 ABI (`libplotato_ffi`) with a pipe-friendly R API designed for R 4.1+ (`|>`), headless servers, R-universe, and CRAN packaging.

## Features

- Pipe-friendly S3 `plotato_figure` API (`|>`): `plotato_figure()`, `plt_plot()`, `plt_scatter()`, `plt_bar()`, `plt_hist()`, `plt_heatmap()`, `plt_errorbar()`, `plt_fill_between()`, `plt_contour()`, `plt_annotate()`, `plt_format()`, `plt_legend()`, `plt_colorbar()`, and `plt_save()`.
- Multi-panel subplot grids with 1-based R axis indexing (`ax = 1L`, `2L`, ...) and non-destructive patchwork composition (`plt_compose_h()`, `plt_compose_v()`).
- Curated publication presets (`plt_journal_preset("nature", columns = 1)`), publication accessibility linting (`plt_check()`), and color-vision-deficiency simulation (`plt_to_cvd_png()`).
- Slim headless CPU builds: compiles `libplotato_ffi` with `--no-default-features` (zero `wgpu` / Vulkan / GPU driver dependencies) while keeping full vector SVG, PDF, interactive HTML, and CPU PNG rendering.

## Installation

### From a local checkout of the Plotato repository

Build the slim CPU-only C99 shared library (or let `configure` build it automatically if `cargo` is on `PATH`):

```sh
cargo build --release --no-default-features -p plotato-ffi
PLOTATO_LIB_DIR="$(pwd)/target/release" R CMD INSTALL r
```

To enable optional `wgpu` GPU rasterization when building via `configure`, set `PLOTATO_R_FEATURES=wgpu` before running `R CMD INSTALL r`.

### Using a prebuilt or system `libplotato_ffi`

If `libplotato_ffi` is installed via system packages (`pkg-config`) or unpacked into a custom directory:

```sh
PLOTATO_LIB_DIR=/path/to/lib PLOTATO_INCLUDE_DIR=/path/to/include R CMD INSTALL r
```

## Quick Start

```r
library(plotato)

x <- seq(0, 2 * pi, length.out = 100)

fig <- plotato_figure(1, 2, width = 7.5, height = 3.2, dpi = 150) |>
  plt_theme("publication") |>
  plt_suptitle("Plotato from R") |>
  plt_plot(x, sin(x), ax = 1, label = "sin(x)", color = "#1d4e89", linewidth = 1.6) |>
  plt_scatter(x[seq(1, 100, 10)], cos(x[seq(1, 100, 10)]), ax = 1, size = 24, label = "cos(x)") |>
  plt_format(ax = 1, title = "Signals", xlabel = "Angle (rad)", ylabel = "Amplitude", grid = TRUE) |>
  plt_legend(ax = 1, loc = "upper right") |>
  plt_hist(rnorm(500), ax = 2, bins = 24, density = TRUE, color = "#e07a5f") |>
  plt_format(ax = 2, title = "Distribution", xlabel = "Value", ylabel = "Density")

plt_save(fig, "demo.svg")
plt_save(fig, "demo.pdf")
plt_save(fig, "demo.png")
plt_save(fig, "demo.html")
```

## Running Tests & Checks

```sh
PLOTATO_LIB_DIR="$(pwd)/target/release" R CMD check --no-manual r
```
