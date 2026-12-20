<div align="center">
  <p>
    <a href="https://plotato.readthedocs.io"><img src="https://raw.githubusercontent.com/cvanelteren/plotato/main/website/assets/Plotato-Jump.gif" width="144" height="144" alt="Rösti, the Plotato mascot" /></a>&nbsp;&nbsp;&nbsp;&nbsp;<a href="https://plotato.readthedocs.io"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cvanelteren/plotato/main/website/assets/readme_wordmark_dark.svg" /><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/cvanelteren/plotato/main/website/assets/readme_wordmark_light.svg" /><img src="https://raw.githubusercontent.com/cvanelteren/plotato/main/website/assets/readme_wordmark_dark.svg" width="410" height="144" alt="Plotato v0.3.0" /></picture></a>
  </p>
  <p><strong>First public release (<code>v0.3.0</code>)</strong></p>
</div>

<p align="center">
  <a href="https://plotato.readthedocs.io/en/latest/plot-types">
    <img src="https://raw.githubusercontent.com/cvanelteren/plotato/main/website/assets/readme_showcase.svg" width="900" alt="Plotato 3x2 dark-stage vector plate: WCS sky map, curved quiver, network graph, Robinson projection, filled contours, and ternary simplex" />
  </a>
</p>

<p align="center">
  <a href="https://plotato.readthedocs.io/en/latest/benchmarks">
    <img src="https://raw.githubusercontent.com/cvanelteren/plotato/main/website/public/generated/benchmarks/bench_speedup.svg" width="760" alt="Plotato speedup over UltraPlot across PNG, SVG, and PDF backends" />
  </a>
</p>

## What Plotato is

Plotato is a pure-Rust 13-crate plotting engine with a drop-in Matplotlib and UltraPlot Python API, a Rust crate, Julia FFI, and a C99 ABI. All five native backends (`wgpu`, `SVG`, `PDF`, `Typst`, and `WASM-HTML`) render benchmark figures in under 100 ms.

## Highlights in `v0.3.0`

- Five native backends (`wgpu`, `SVG`, `PDF`, `Typst`, and `WASM-HTML`) export figures from one shared scene graph.
- A `gpui 0.3` desktop viewer opens interactive GPU windows with pan, zoom, and cursor readouts.
- Cartographic, astronomical, and compositional plots support 42 geo projections, Astropy WCS sky coordinates, and ternary simplex axes.
- Annotation helpers add `plotato.patches` artists and `ax.card()` callouts.
- Configuration reads `plotatorc`, and Rösti prints typo-aware error hints (disable with `rosti_messages: false`).
- Four interfaces share the same core: Python (`0.3.0`), Rust (`0.3.0`), Julia FFI (`0.1.0` through `libplotato_ffi`), and a C99 ABI (`include/plotato.h`).
- Visual compatibility work tracks UltraPlot's visual test suite.

## Install and quickstart

| Language | Install |
| --- | --- |
| Python | `pip install plotato` |
| Rust | `cargo add plotato` |
| Julia | `Pkg.add(url="https://github.com/cvanelteren/plotato", subdir="julia")` |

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

## Links

- [Docs](https://plotato.readthedocs.io)
- [Benchmarks](https://plotato.readthedocs.io/en/latest/benchmarks)
- [API Network Explorer](https://plotato.readthedocs.io/en/latest/api#concept-map)
- [AI Policy](https://github.com/cvanelteren/plotato/blob/main/AI_POLICY.md)
- [Citation (`CITATION.cff`)](https://github.com/cvanelteren/plotato/blob/main/CITATION.cff)
