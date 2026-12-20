# MegaPlot Benchmarks

Latest snapshot: **`v0.3.0`** (`megaplot 0.3.0`, commit `479afe5`, 2026-12-19T16:27:54Z)

Environment: Python 3.13.0 · NumPy 2.3.4 · Matplotlib 3.11.2 · UltraPlot 2.7.1.dev5+g722a872d4 · 16 CPUs (`Linux-7.3.8-zen1-1-zen-x86_64-with-glibc2.44`)

![MegaPlot Benchmarks](./benchmark_latest.svg)

## Latest Results (median ms, lower is better)

| Workload | MegaPlot | Matplotlib | Speedup vs MPL | UltraPlot | Speedup vs UltraPlot |
|---|---:|---:|---:|---:|---:|
| 2x2 Grid (SVG) | **1.68 ms** | 298.24 ms | **177.2×** | 433.00 ms | **257.3×** |
| 2x2 Grid (PDF) | **4.05 ms** | 304.17 ms | **75.1×** | 397.63 ms | **98.2×** |
| 10k Scatter (PNG) | **3.25 ms** | 179.25 ms | **55.1×** | 326.57 ms | **100.5×** |
| 100k Line (PNG) | **4.58 ms** | 61.38 ms | **13.4×** | 134.31 ms | **29.4×** |
| 3D 60x60 (PNG) | **5.40 ms** | 76.51 ms | **14.2×** | N/A | N/A |
| 3D 180x180 (PNG) | **12.16 ms** | 185.85 ms | **15.3×** | N/A | N/A |

## Version History (MegaPlot median ms)

| Version | Date | 2x2 Grid (SVG) | 2x2 Grid (PDF) | 10k Scatter (PNG) | 100k Line (PNG) | 3D 60x60 (PNG) | 3D 180x180 (PNG) |
|---|---|---:|---:|---:|---:|---:|---:|
| `v0.1.0` | 2026-12-19 | 1.62 ms | 3.48 ms | 7.62 ms | 12.92 ms | 4.16 ms | 11.85 ms |
| `v0.2.0` | 2026-12-19 | 1.63 ms | 4.05 ms | 3.11 ms | 6.27 ms | 6.01 ms | 10.83 ms |
| `v0.3.0` | 2026-12-19 | 1.68 ms | 4.05 ms | 3.25 ms | 4.58 ms | 5.40 ms | 12.16 ms |

Re-run and record a new version snapshot:
```bash
micromamba run -n ultraplot-dev python benchmarks/run_benchmarks.py --label v0.2.0
```
