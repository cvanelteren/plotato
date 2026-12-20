# plotato

> **Serious plots. Silly name.**
>
> *Runs on a potato.*

```text
       .-----------.
     .'             '.
    /    o       o    \
   |                   |
   |   ___.-'^'-.___   |
    \                 /
     '.             .'
       '-----------'
```

A ground-up, 13-crate **pure-Rust scientific plotting engine** with a drop-in **UltraPlot** Python API, native Rust & Julia FFI, GPU/vector/web backends, and a native `gpui 0.3` interactive desktop viewer — delivering publication-quality multi-panel figures **10×–67× faster** than Matplotlib and UltraPlot with zero Matplotlib overhead underneath.

- **PyPI**: `pip install plotato` ([pypi.org/project/plotato](https://pypi.org/project/plotato/))
- **crates.io**: `cargo add plotato` ([crates.io/crates/plotato](https://crates.io/crates/plotato))
- **Julia**: `julia/Plotato.jl` over `libplotato_ffi` (`include/plotato.h`)
- **Mascot**: **Rösti** — a sprinting golden potato with sprout leaves, terracotta sneakers, and a data-curve trail.

## Highlights

- **Runs on a potato**: All 5 rendering/export backends (`wgpu`, `SVG`, `PDF`/`krilla`, `Typst`, `WASM/HTML`) render under **100 ms** even on 50k-point workloads (median **14 ms** across all 199 official UltraPlot visual tests).
- **Drop-in Matplotlib + UltraPlot API**: `import plotato as plt` (or `import plotato as uplt`) executes all 199/199 unmodified official UltraPlot visual tests across 16 modules (mosaics, `refwidth`, 5-level axis sharing, panels, twins/offset spines, insets, outer/inset/aligned/queued colorbars & legends, 42 pure-Rust geo projections + WCS + polar/Taylor, statistical plots, scales/norms/tickers, `rc`, and Seaborn `ax=`).
- **Interactive everywhere**: Native `gpui 0.3` desktop viewer (`fig.show(window=True)`), Jupyter/Zed notebook magic (`%plotato`), and standalone interactive `WASM/HTML` exports.

See [DESIGN.md](./DESIGN.md), [ARCHITECTURE.md](./ARCHITECTURE.md), and [website/](./website/) for architecture notes, benchmarks, and documentation.
