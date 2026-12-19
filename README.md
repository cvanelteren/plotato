# MegaPlot

A ground-up, Rust-powered scientific plotting engine aiming to be the fastest plotter in the world while matching **UltraPlot's** visual aesthetic, publication defaults, and **Matplotlib's** feature breadth—without Matplotlib's architectural weaknesses.

## Goals

- **Speed**: Sub-millisecond GPU-accelerated 2D & 3D rendering (`wgpu`), zero Python-object-per-primitive overhead, 60–120 FPS interactive pan/zoom/3D orbit.
- **UltraPlot Look & Defaults**: Clean typography, perceptual colormaps & property cycles, aligned subplot grids, shared axes with smart tick hiding, outer/spanning colorbars and legends, and publication-ready defaults out of the box.
- **First-Class Web Export**: Same Rust engine compiled to WebAssembly (`wasm32`) for interactive HTML/web embeds (hover, pan/zoom, legend toggle, 3D orbit) without writing D3 or JavaScript.
- **Publication Vector Export**: Crisp `SVG` and `PDF` output (targeting Rust-native `krilla` / `typst` for math and typography).
- **Python First, Multi-Language Core**: Python (`PyO3`) bindings are the first-class primary interface, with idiomatic **Rust** and **Julia** interfaces planned later over the same Rust core.
- **AI-Friendly & Ergonomic**: Matplotlib-familiar plotting functions (`subplots`, `plot`, `scatter`, `bar`, `boxplot`, `violinplot`, `hist`, `imshow`, `contour`, `plot_surface`, …) backed by a typed, serializable scene graph / plot spec.

See [DESIGN.md](./DESIGN.md) for architecture notes, design principles, and roadmap.
