# Changelog

All notable changes to Plotato are documented in this file.
Full narrative release notes live in `docs/releases/`.

## [0.9.0] - 2026-12-28

Full release notes: [docs/releases/v0.9.0.md](docs/releases/v0.9.0.md)

### Performance

- Sped up end-to-end rendering across all backends relative to `v0.8.0` (12-workload geomean at 150 DPI): Vector SVG `2.36x` (`145.0x` vs Matplotlib 3.11), Vector PDF `2.21x` (`66.4x` vs Matplotlib), GPU PNG `1.64x` (`62.6x` vs Matplotlib), and CPU PNG `2.01x` (`26.8x` vs Matplotlib).
- Cut cold `import plotato` time from `8.51 ms` to `4.95 ms` (`1.72x` faster).
- Accelerated heavy CPU PNG workloads: 50k colored scatter dropped from `158.6 ms` to `11.1 ms` (`14.3x`), and 100x100 `contourf` dropped from `81.0 ms` to `13.2 ms` (`6.1x`).
- Added parallel per-subplot CPU rendering (`1.8x` faster on 4x4 grids, `1.6x` on 3x3 grids) and a thread-local ASCII glyph cache.
- Made dense 100k-line PDF export `3.6x` faster (`50.7 ms` to `14.0 ms`) with smaller output files.
- Accelerated orthographic GPU globes (`10.1 ms` to `2.9 ms`, `3.5x`) and 3D surface SVGs (`6.7 ms` to `1.6 ms`, `4.2x`).
- Cut 100k-point hover hit-testing in `plotato-window` from `1.2 s` to `0.56 ms` and sped up browser WASM hit-testing by `74x`.

### Added

- Visual **Anatomy of a figure** guide with interactive Matplotlib side-by-side toggle and **Why Plotato** architecture guide on the documentation site.
- Interactive `v0.9.0` runtime distribution benchmark explorer on `/benchmarks`.
- Typed `PlotatoError` exception hierarchy in Python (compatible with `ValueError` and `RuntimeError`).
- Cross-language `DisplayList` and `PlotRecipe` plugin support across Python, Julia, R, and C99 FFI.
- Native `fontfamily` propagation for `ax.text` and `fig.text` in SVG output.

### Changed

- Unified lowering across all five backends and cleared static typing, Clippy, unwrap, and file-size debt across the workspace.
- Trimmed the pre-1.0 public API surface: tighter Rust crate root without leaked internal constants, cleaner Python top-level namespace, compact 3-tool default for `plotato-mcp`, and CI coverage for the `polars` feature (#212, #213).

### Fixed

- PDF bar baselines on logarithmic axes, SVG inset clipping, and float `zorder` handling in `fill_between`.
- Mobile navigation menu and touch-friendly Guides dropdown on the documentation website.

## [0.8.0] - 2026-12-27

Full release notes: [docs/releases/v0.8.0.md](docs/releases/v0.8.0.md)

- GPU-accelerated `Scene3D` rendering, volumetric raymarching, compute datashading, and deterministic multi-threaded CPU 3D publication export with 137.4x BVH speedup.
- Additive `DisplayList` paint IR, `PlotRecipe` trait, declarative reactive widgets (`InteractiveSpec` and `ReactiveRuntime`), pure-Rust regional CRSs, multi-band GeoTIFFs, immutable `+` grammar syntax, full R FFI parity, and 0 docstring baseline violations across all 5 languages.

## [0.7.0] - 2026-12-27

Full release notes: [docs/releases/v0.7.0.md](docs/releases/v0.7.0.md)

- Zero-GDAL cartography, pure-Rust GIS readers, lossless publication TIFF export, Arrow-native grammar, real-time `stream_plot` telemetry, R package, `@plotato/wasm` browser engine, and `plotato-mcp` server.
