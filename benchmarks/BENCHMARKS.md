# Plotato Benchmarks

Latest snapshot: **`v0.9.0`** (`plotato 0.9.0`, 2026-12-28)

Environment: Python 3.13 | NumPy 2.3.4 | Matplotlib 3.11.2 | UltraPlot 2.7.1 | Cartopy 0.25.0 | Linux x86_64 (discrete Vulkan GPU) | 150 DPI. Plotato `v0.9.0` and `v0.8.0` are ABBA-interleaved, with 3 warmup runs followed by 12 measured runs (6 for workloads over 150 ms), reporting warm medians.

![Plotato v0.9.0 Runtime Distributions](../website/public/images/v090-runtime-distributions.svg)

## Headline Geomean Speedups (12 scientific workloads, 150 DPI)

Every Plotato `v0.9.0` workload finishes between **0.18 ms** and **21.7 ms**, compared with **82.5 ms to 3.48 s** for Matplotlib and **117 ms to 4.08 s** for UltraPlot.

| Backend (12-plot geomean) | vs v0.8.0 | vs Matplotlib 3.11 | vs UltraPlot 2.7 |
|---|---:|---:|---:|
| Vector SVG | **2.36x** | **145.0x** | **156.8x** |
| Vector PDF | **2.21x** | **66.4x** | **69.3x** |
| GPU PNG (150 DPI) | **1.64x** | **62.6x** | **67.9x** |
| CPU PNG (150 DPI) | **2.01x** | **26.8x** | **29.1x** |
| Cold import (`import plotato`) | **1.72x** | **74.5x** | 0.98x* |

*\*UltraPlot 2.7.1 defers importing Matplotlib until the first `subplots()` call (`4.84 ms` bare import vs `4.95 ms` for Plotato `v0.9.0`, `8.51 ms` for `v0.8.0`, and `368.9 ms` for `matplotlib.pyplot`).*

![Plotato v0.8.0 to v0.9.0 Speedup Highlights](../website/public/images/v090-wave-speedups.svg)

## 12-Workload Timing Matrix (warm median ms, lower is better)

| Workload | Plotato SVG | Plotato PDF | Plotato GPU PNG | Plotato CPU PNG | v0.8.0 SVG / CPU | Matplotlib SVG / PNG | UltraPlot SVG / PNG |
|---|---:|---:|---:|---:|---:|---:|---:|
| Simple line (3 curves) | **0.30 ms** | **1.08 ms** | **2.39 ms** | **4.49 ms** | 0.92 / 5.76 ms | 103.0 / 117.6 ms | 117.1 / 149.1 ms |
| Polar plot | **0.18 ms** | **0.76 ms** | **2.01 ms** | **5.43 ms** | 0.52 / 6.60 ms | 115.4 / 134.7 ms | 188.4 / 214.9 ms |
| Taylor diagram | **0.64 ms** | **1.38 ms** | **2.89 ms** | **14.48 ms** | 0.76 / 15.68 ms | 174.6 / 196.3 ms | 281.7 / 311.7 ms |
| Publication 2x2 | **1.13 ms** | **3.06 ms** | **5.16 ms** | **11.33 ms** | 2.25 / 13.79 ms | 340.7 / 340.2 ms | 444.3 / 487.2 ms |
| Grid 3x3 | **0.94 ms** | **2.26 ms** | **7.26 ms** | **15.86 ms** | 3.73 / 20.95 ms | 432.7 / 505.2 ms | 629.9 / 727.9 ms |
| Dense line 100k | **8.75 ms** | **13.95 ms** | **5.57 ms** | **21.71 ms** | 8.07 / 23.44 ms | 82.5 / 230.0 ms | 165.6 / 330.2 ms |
| Colored scatter 50k | **9.74 ms** | **21.68 ms** | **6.14 ms** | **11.12 ms** | 31.98 / 158.62 ms | 2,346.1 / 626.7 ms | 2,908.8 / 1,061.2 ms |
| Contourf 100x100 | **6.73 ms** | **11.24 ms** | **4.47 ms** | **13.23 ms** | 20.44 / 80.96 ms | 127.4 / 135.0 ms | 177.9 / 207.6 ms |
| Geo Robinson | **1.29 ms** | **3.48 ms** | **3.13 ms** | **5.25 ms** | 3.16 / 15.89 ms | 762.3 / 715.7 ms | 206.5 / 155.9 ms |
| Geo Orthographic | **1.38 ms** | **3.23 ms** | **2.93 ms** | **4.36 ms** | 4.23 / 16.46 ms | 336.3 / 310.5 ms | 161.4 / 129.3 ms |
| 3D Surface 60x60 | **1.61 ms** | **6.27 ms** | **3.15 ms** | **9.63 ms** | 6.73 / 11.06 ms | 140.7 / 130.4 ms | 161.3 / 150.2 ms |
| Datashader 1M | **17.51 ms** | **12.04 ms** | **10.76 ms** | **14.20 ms** | 21.12 / 18.86 ms | 330.7 / 295.1 ms | 287.8 / 304.2 ms |

## Layout, Projected Geo, Native Animations, and Interactive Hover

| Workload | Plotato | Baseline | Speedup / Notes |
|---|---:|---:|---|
| 100k-point hover hit-test (`plotato-window`) | **0.56 ms** | 1,200 ms (`v0.8.0`) | ~2,100x faster (browser WASM hit-testing `74x` faster) |
| Warm 1x1 layout (`solve_layout`, zero-copy OpenType metrics) | **39.3 us** | 38.2 us (heuristic) | 0.00% glyph width error (+1.1 us) |
| 1024x1024 UTM 31N -> 800x500 Orthographic (reproj only) | **89.0 ms** | 785.7 ms (`pyproj 3.7.1`) | **8.82x** faster (4.49 Mpix/s, 0.5-1.4 nm accuracy) |
| 100,000 UTM 31N vertices -> WGS84 | **24.5 ms** | 27.8 ms (`pyproj 3.7.1`) | **1.13x** faster (4.08 Mpts/s, zero external deps) |
| 60-frame 150 DPI animation -> APNG (900x600, 30 FPS) | **742 ms** | n/a | 12.36 ms/frame (**80.9 FPS**, pure Rust) |
| 60-frame 150 DPI animation -> GIF (900x600, 30 FPS) | **851 ms** | 16,618 ms (Matplotlib) | **19.5x** faster (70.5 FPS, full-frame exact palette) |
| 60-frame 150 DPI animation -> MP4 (900x600, 30 FPS) | **1,010 ms** | 6,273 ms (Matplotlib) | **6.21x** faster (59.4 FPS, zero-copy `ffmpeg` pipe) |
| Interactive 3D HTML embed (30x30 surface + 500 scatter) | **5.52 ms/frame** | n/a | ~167 FPS Canvas2D orbit (89.0 KB 3D payload) |

## Early Version History (Plotato median ms)

| Version | Date | 2x2 Grid (SVG) | 2x2 Grid (PDF) | 10k Scatter (PNG) | 100k Line (PNG) | 3D 60x60 (PNG) | 3D 180x180 (PNG) |
|---|---|---:|---:|---:|---:|---:|---:|
| `v0.1.0` | 2026-12-19 | 1.62 ms | 3.48 ms | 7.62 ms | 12.92 ms | 4.16 ms | 11.85 ms |
| `v0.2.0` | 2026-12-19 | 1.63 ms | 4.05 ms | 3.11 ms | 6.27 ms | 6.01 ms | 10.83 ms |
| `v0.3.0` | 2026-12-19 | 1.68 ms | 4.05 ms | 3.25 ms | 4.58 ms | 5.40 ms | 12.16 ms |

Explore the interactive `v0.9.0` benchmark charts at [plotato.readthedocs.io/en/latest/benchmarks](https://plotato.readthedocs.io/en/latest/benchmarks).
