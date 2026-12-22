# Plotato Benchmarks

Latest snapshot: **`v0.5.0+`** (`plotato 0.5.0`, commit `a522640`, 2026-12-22)

Environment: Python 3.13 · NumPy 2.3.4 · Matplotlib 3.11.2 · UltraPlot 2.7 · Linux x86_64 · 150 DPI (median of 5 warm runs after 1 warmup unless noted)

![Plotato Speedup Overview](../website/public/generated/benchmarks/bench_speedup.svg)

## Core 5-Backend Matrix (median ms, lower is better)

Every Plotato backend completes every core workload in **under 50 ms** (more than 3× faster than a human blink).

| Workload | Plotato PNG (wgpu) | Plotato SVG | Plotato PDF (krilla + zlib-rs) | Plotato Typst | Plotato HTML | UltraPlot PNG / PDF | Matplotlib PNG / PDF | PNG Speedup (vs UPLT / MPL) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense Scatter 50k | **15.7 ms** | **34.0 ms** | **48.2 ms** | **46.8 ms** | **49.9 ms** | 973.9 / 4,144.9 ms | 576.1 / 3,647.4 ms | **62.2× / 36.8×** |
| Multi-Subplot 2×2 | **9.6 ms** | **3.2 ms** | **6.5 ms** | **3.9 ms** | **7.8 ms** | 524.6 / 455.7 ms | 317.3 / 281.0 ms | **54.9× / 33.2×** |
| Global Geo Map | **9.5 ms** | **21.4 ms** | **28.6 ms** | **23.8 ms** | **24.6 ms** | 731.5 / 662.4 ms | 1,104.4 / 1,138.0 ms | **77.0× / 116.2×** |
| Contourf + Colorbar | **13.2 ms** | **22.4 ms** | **28.3 ms** | **26.8 ms** | **24.9 ms** | 285.0 / 234.6 ms | 132.6 / 130.1 ms | **21.6× / 10.1×** |
| 3D Surface 60×60 | **7.3 ms** | **7.3 ms** | **15.5 ms** | **8.1 ms** | **10.4 ms** | 154.0 / 199.8 ms | 129.0 / 195.5 ms | **21.2× / 17.8×** |

## Layout, Direct CPU, `zlib-rs` PDF, Projected Geo & Native Animations (release build)

| Workload | Plotato | Baseline | Speedup / Notes |
|---|---:|---:|---|
| Warm 1×1 layout (`solve_layout`, zero-copy OpenType metrics) | **39.3 µs** | 38.2 µs (heuristic) | 0.00% glyph width error (+1.1 µs) |
| Publication figure CPU PNG (150 DPI: lines, scatter, `twinx`, patches, bbox arrow, rich mathtext) | **8.95 ms** | 39.74 ms (`resvg`) | **4.44×** faster (pure raster 6.18×, SSIM 0.954) |
| 100k-point compressed PDF (`to_pdf(compress=True)`, `zlib-rs`) | **74.3 ms** | 621.9 ms (`miniz_oxide`) | **8.37×** faster, 764.7 KB, Poppler SSIM 1.000000 |
| 1024×1024 UTM 31N → 800×500 Orthographic (reproj only) | **89.0 ms** | 785.7 ms (`pyproj 3.7.1`) | **8.82×** faster (4.49 Mpix/s, 148.8 ms E2E PNG, 0.5–1.4 nm accuracy) |
| 100,000 UTM 31N vertices → WGS84 | **24.5 ms** | 27.8 ms (`pyproj 3.7.1`) | **1.13×** faster (4.08 Mpts/s, zero external deps) |
| 60-frame 150 DPI animation → APNG (900×600, 30 FPS) | **742 ms** | — | 12.36 ms/frame (**80.9 FPS**, pure Rust) |
| 60-frame 150 DPI animation → GIF (900×600, 30 FPS) | **851 ms** | 16,618 ms (Matplotlib) | **19.5×** faster (70.5 FPS, full-frame exact palette) |
| 60-frame 150 DPI animation → MP4 (900×600, 30 FPS) | **1,010 ms** | 6,273 ms (Matplotlib) | **6.21×** faster (59.4 FPS, zero-copy `ffmpeg` pipe) |
| Interactive 3D HTML embed (30×30 surface + 500 scatter) | **5.52 ms/frame** | — | ~167 FPS Canvas2D orbit (89.0 KB 3D payload) |

## Early Version History (Plotato median ms)

| Version | Date | 2x2 Grid (SVG) | 2x2 Grid (PDF) | 10k Scatter (PNG) | 100k Line (PNG) | 3D 60x60 (PNG) | 3D 180x180 (PNG) |
|---|---|---:|---:|---:|---:|---:|---:|
| `v0.1.0` | 2026-12-19 | 1.62 ms | 3.48 ms | 7.62 ms | 12.92 ms | 4.16 ms | 11.85 ms |
| `v0.2.0` | 2026-12-19 | 1.63 ms | 4.05 ms | 3.11 ms | 6.27 ms | 6.01 ms | 10.83 ms |
| `v0.3.0` | 2026-12-19 | 1.68 ms | 4.05 ms | 3.25 ms | 4.58 ms | 5.40 ms | 12.16 ms |

Re-run the 5-workload backend suite and regenerate the website SVGs:
```bash
micromamba run -n ultraplot-dev python benchmarks/bench_v05_backends.py
micromamba run -n ultraplot-dev python website/scripts/generate_benchmarks.py
```
