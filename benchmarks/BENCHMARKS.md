# MegaPlot Benchmarks

Latest snapshot: **`v0.2.0`** (`megaplot 0.2.0`, commit `a9b77b5`, 2026-12-19T15:29:30Z)

Environment: Python 3.13.0 · NumPy 2.3.4 · Matplotlib 3.11.2 · UltraPlot 2.7.1.dev5+g722a872d4 · 16 CPUs (`Linux-7.3.8-zen1-1-zen-x86_64-with-glibc2.44`)

![MegaPlot Benchmarks](./benchmark_latest.svg)

## Latest Results (median ms, lower is better)

| Workload | MegaPlot | Matplotlib | Speedup vs MPL | UltraPlot | Speedup vs UltraPlot |
|---|---:|---:|---:|---:|---:|
| 2x2 Grid (SVG) | **1.63 ms** | 272.23 ms | **167.0×** | 429.77 ms | **263.7×** |
| 2x2 Grid (PDF) | **4.05 ms** | 299.65 ms | **74.0×** | 395.52 ms | **97.7×** |
| 10k Scatter (PNG) | **3.11 ms** | 186.11 ms | **59.9×** | 353.93 ms | **113.9×** |
| 100k Line (PNG) | **6.27 ms** | 65.05 ms | **10.4×** | 129.30 ms | **20.6×** |
| 3D 60x60 (PNG) | **6.01 ms** | 74.92 ms | **12.5×** | N/A | N/A |
| 3D 180x180 (PNG) | **10.83 ms** | 168.70 ms | **15.6×** | N/A | N/A |

## Version History (MegaPlot median ms)

| Version | Date | 2x2 Grid (SVG) | 2x2 Grid (PDF) | 10k Scatter (PNG) | 100k Line (PNG) | 3D 60x60 (PNG) | 3D 180x180 (PNG) |
|---|---|---:|---:|---:|---:|---:|---:|
| `v0.1.0` | 2026-12-19 | 1.62 ms | 3.48 ms | 7.62 ms | 12.92 ms | 4.16 ms | 11.85 ms |
| `v0.2.0` | 2026-12-19 | 1.63 ms | 4.05 ms | 3.11 ms | 6.27 ms | 6.01 ms | 10.83 ms |

Re-run and record a new version snapshot:
```bash
micromamba run -n ultraplot-dev python benchmarks/run_benchmarks.py --label v0.2.0
```
