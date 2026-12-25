# Plotato.jl

[![Julia General](https://img.shields.io/badge/dynamic/regex?url=https%3A%2F%2Fjuliahub.com%2Fdocs%2FGeneral%2FPlotato%2Fstable%2Fversion.svg&search=%3E(v%5B0-9.%5D%2B)%3C&replace=%241&label=JuliaHub&color=9558B2)](https://juliahub.com/ui/Packages/General/Plotato)
[![Docs](https://readthedocs.org/projects/plotato/badge/?version=latest)](https://plotato.readthedocs.io/en/latest/api#julia)
[![CI](https://github.com/cvanelteren/plotato/actions/workflows/ci.yml/badge.svg)](https://github.com/cvanelteren/plotato/actions/workflows/ci.yml)

Idiomatic Julia bindings for [Plotato](https://github.com/cvanelteren/plotato), a pure-Rust scientific plotting engine with SVG, PDF (`krilla`), PNG (GPU `wgpu` and pure-Rust CPU rasterizer), Typst, and portable offline HTML output.

This subdirectory contains the Julia package (`Plotato`) within the main Plotato monorepo. It calls into the C99 ABI exported by the `plotato-ffi` crate (`libplotato_ffi`).

## Installation

`Plotato` is registered in the [Julia General registry](https://juliahub.com/ui/Packages/General/Plotato):

```julia
using Pkg
Pkg.add("Plotato")
```

## Quick Start

```julia
using Plotato

fig, ax = subplots(1, 1; figsize=(5.0, 3.5), dpi=150.0)
x = range(0, 2pi, length=100)
plot!(ax, x, sin.(x); label="sin(x)", color="#1D4E89", linewidth=1.8)
scatter!(ax, x[1:10:end], cos.(x[1:10:end]); size=24.0, label="cos(x)")
format!(ax; title="Trigonometric Signals", xlabel="Angle (rad)", ylabel="Amplitude")
legend!(ax; loc="upper right")

savefig(fig, "signals.svg")
savefig(fig, "signals.pdf")
savefig(fig, "signals.png")
free!(fig)
```

## Development & Local Library Override

When developing against a local checkout of the Plotato Rust workspace:

```bash
cargo build --release -p plotato-ffi
julia --project=julia -e 'using Pkg; Pkg.test()'
```

You can point `Plotato.jl` to a locally built `libplotato_ffi` library via `PLOTATO_LIB=/path/to/libplotato_ffi.so` (or via `Preferences.jl` through `plotato_ffi_jll`). Prebuilt native libraries are shipped automatically via [`plotato_ffi_jll`](https://github.com/JuliaBinaryWrappers/plotato_ffi_jll.jl).

## Documentation

- Main repository and architecture overview: [github.com/cvanelteren/plotato](https://github.com/cvanelteren/plotato)
- Package listing in Julia General: [juliahub.com/ui/Packages/General/Plotato](https://juliahub.com/ui/Packages/General/Plotato)
- Unified 4-language API reference and gallery: [plotato.readthedocs.io](https://plotato.readthedocs.io/en/latest/api#julia)
- C99 header contract: [`include/plotato.h`](../include/plotato.h)
