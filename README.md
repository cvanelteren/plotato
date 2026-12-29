<div align="center">
  <p><a href="https://plotato.readthedocs.io"><img src="website/assets/Plotato-Jump.gif" width="152" height="152" alt="Rösti, the Plotato mascot" /></a>&nbsp;&nbsp;&nbsp;&nbsp;<a href="https://plotato.readthedocs.io"><picture><source media="(prefers-color-scheme: dark)" srcset="website/assets/readme_wordmark_dark.svg" /><source media="(prefers-color-scheme: light)" srcset="website/assets/readme_wordmark_light.svg" /><img src="website/assets/readme_wordmark_dark.svg" width="430" height="152" alt="plotato - Serious plots. Silly name. Runs on a potato." /></picture></a></p>
  <p>
    <a href="https://pypi.org/project/plotato/"><img src="https://img.shields.io/pypi/v/plotato?color=ebb04d&label=PyPI" alt="PyPI" /></a>
    <a href="https://crates.io/crates/plotato"><img src="https://img.shields.io/crates/v/plotato?color=d95840&label=crates.io" alt="crates.io" /></a>
    <a href="https://juliahub.com/ui/Packages/General/Plotato"><img src="https://img.shields.io/badge/dynamic/regex?url=https%3A%2F%2Fjuliahub.com%2Fdocs%2FGeneral%2FPlotato%2Fstable%2Fversion.svg&amp;search=%3E(v%5B0-9.%5D%2B)%3C&amp;replace=%241&amp;label=JuliaHub&amp;color=9558B2" alt="Julia General" /></a>
    <a href="https://github.com/cvanelteren/plotato/blob/badges/downloads.json"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/cvanelteren/plotato/badges/badge-total.json" alt="Downloads" /></a>
    <a href="https://plotato.readthedocs.io"><img src="https://readthedocs.org/projects/plotato/badge/?version=latest" alt="Docs" /></a>
    <a href="https://github.com/cvanelteren/plotato/actions/workflows/ci.yml"><img src="https://github.com/cvanelteren/plotato/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
    <a href="https://codecov.io/gh/cvanelteren/plotato"><img src="https://codecov.io/gh/cvanelteren/plotato/graph/badge.svg" alt="Codecov" /></a>
    <a href="https://github.com/cvanelteren/plotato/pulls"><img src="https://img.shields.io/badge/PRs-welcome-9ec165" alt="PRs Welcome" /></a>
    <a href="https://doi.org/10.5281/zenodo.25457745"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25457745.svg" alt="DOI" /></a>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-8b7b70" alt="License" /></a>
    <a href="https://github.com/sponsors/cvanelteren"><img src="https://img.shields.io/badge/Sponsor-%E2%99%A5-d95840" alt="Sponsor" /></a>
  </p>
</div>

<p align="center">
  <a href="https://plotato.readthedocs.io/en/latest/showcase/symmetry-geometry-chaos">
    <img src="website/public/images/showcase/symmetry-geometry-chaos.png" width="900" alt="Symmetry, Geometry and Chaos: five-panel scientific poster with 2.78 million points rendered natively in Plotato" />
  </a>
</p>

<p align="center">
  <a href="https://plotato.readthedocs.io/en/latest/benchmarks">
    <img src="website/public/generated/benchmarks/bench_speedup.svg" width="760" alt="Plotato speedup over UltraPlot across PNG, SVG, and PDF backends" />
  </a>
  <br />
  <sub>&lt; 100 ms across all 5 native backends (wgpu, SVG, PDF, Typst, WASM/HTML), faster than a human blink.</sub>
</p>

### Why Plotato?

<p align="center">
  <a href="https://plotato.readthedocs.io/en/latest/why-plotato/">
    <img src="website/public/images/why-plotato-architecture.png" width="900" alt="Why Plotato: One pure-Rust scientific plotting engine rendered natively by Plotato — Write Once (Python Matplotlib/UltraPlot API and ggplot2 '+' grammar, Rust/Julia/R/WASM, MCP Server) into One Portable Core (FigureSpec IR, Constraint Layout Solver, DisplayList and Scene3D IR, Zero-GDAL Native GIS, 89 Scientific Plot Types and fig.check() QA) and Render Anywhere (Interactive GPU 3D and Volumetric, Publication Vector and 600 DPI TIFF Twin, Write-Once Reactive Delivery)" />
  </a>
</p>

- **Familiar ergonomics + grammar**: Matplotlib/UltraPlot `ax.format()` API and immutable ggplot2-style `+` grammar on one pure-Rust core.
- **One portable IR across 5 languages**: Versioned `FigureSpec` JSON across Python, Rust, Julia, R, and WASM/TypeScript, plus a 159-function C99 ABI and native MCP server.
- **Hybrid GPU 3D + deterministic CPU twin**: Direct WGSL shaders (1M+ points, 2M meshes, `256^3` volumes, 4D `ImageCube`) paired with zero-`wgpu` CPU rendering, SVG, PDF, Typst, and 300/600 DPI LZW TIFF.
- **Write-once interactivity**: One `InteractiveSpec` drives the native `gpui` window, offline standalone HTML5 (no JS to write), and Jupyter widgets, with UI chrome stripped cleanly on static exports.
- **Zero-dependency scientific stack**: Pure-Rust GeoTIFF, Shapefile, GeoPackage, GeoParquet, 58 projections, and 1-line `xarray` `cf_plot` (no GDAL/PROJ/Cartopy) plus 89 domain-native plot types.
- **Built-in publication QA**: `fig.check()` CVD and layout linting, constraint layout solver, native Typst math, editorial/Sanzo Wada palettes, and `DisplayList`/`PlotRecipe` extensibility.

Read the full comparison and design rationale on [Why Plotato](https://plotato.readthedocs.io/en/latest/why-plotato/).

```python
import numpy as np
import plotato as plt

x = np.linspace(0, 4 * np.pi, 300)
fig, axs = plt.subplots(ncols=2, refwidth=3.2, share=False)
axs[0].plot(x, np.sin(x), label="sin")
axs[0].format(title="Signals", xlabel="x", legend="ur")
axs[1].contourf(np.outer(np.sin(x[:40]), np.cos(x[:40])), colorbar="r")
fig.save("figure.svg")  # also .pdf, .png, .typ, .html
```

| Language | Install |
| --- | --- |
| Python | `pip install plotato` |
| Rust | `cargo add plotato` |
| Julia | `Pkg.add("Plotato")` |

### Using Plotato in your research?

If you use Plotato in your research, please cite it (kept in sync with [CITATION.cff](./CITATION.cff)):

<!-- CITATION_BIBTEX_START -->
```bibtex
@software{van_elteren_plotato,
  author  = {van Elteren, Casper},
  title   = {Plotato: High-speed pure-Rust scientific plotting engine with Matplotlib and UltraPlot compatibility},
  year    = {2026},
  version = {0.9.0},
  doi     = {10.5281/zenodo.25457745},
  url     = {https://doi.org/10.5281/zenodo.25457745}
}
```
<!-- CITATION_BIBTEX_END -->

<p align="center">
  <img src="website/assets/plotato_logo.png" width="136" alt="Rösti icon" /><br />
  <strong>Meet Rösti</strong>: typo-aware hints like <code>Rösti couldn't find colormap 'virids'. Did you mean 'viridis'?</code> (disable via <code>rosti_messages: false</code> in <code>plotatorc</code>).
</p>

<p align="center">
  <a href="https://plotato.readthedocs.io">Docs</a> | <a href="https://plotato.readthedocs.io/en/latest/why-plotato/">Why Plotato</a> | <a href="./docs/QUARTO_SPHINX.md">Quarto &amp; Sphinx</a> | <a href="./docs/CODEMODE.md">Code Mode (MCP)</a> | <a href="./ARCHITECTURE.md">Architecture</a> | <a href="./CONTRIBUTING.md">Contributing</a> | <a href="./AI_POLICY.md">AI Policy</a> | <a href="./CITATION.cff">Cite</a> | <a href="https://github.com/sponsors/cvanelteren">Support the dev ♥</a>
</p>
