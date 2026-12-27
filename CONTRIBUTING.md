# Contributing to Plotato

Thank you for contributing to Plotato. This guide covers local development setup, pre-PR verification commands, how to add new plot types without duplicating backend code, and repository hygiene standards.

For crate boundaries, coordinate systems, and rendering architecture, read [ARCHITECTURE.md](./ARCHITECTURE.md) first.

## 1. Local Development Setup

### Prerequisites

- **Rust**: stable toolchain (`rustup toolchain install stable`) plus the WebAssembly target if you touch `plotato-wasm` or lower crates (`rustup target add wasm32-unknown-unknown`).
- **Python**: Python 3.10+ in an isolated virtual environment (`venv`, `conda`, or `micromamba`).
- **Node.js**: Node 20+ and `npm` if you edit documentation pages under `website/`.

### Setting Up Your Environment

```bash
# 1. Create and activate an isolated Python 3.10+ environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install build, lint, and test dependencies
pip install --upgrade pip maturin pytest pytest-xdist ruff numpy

# 3. Build and install the native PyO3 extension in editable mode
maturin develop --release

# 4. (Optional) Install website dependencies for Astro docs builds
npm --prefix website install
```

To verify your build quickly:

```bash
python3 -c "import plotato as plt; fig, ax = plt.subplots(); ax.plot([0, 1, 2], [0, 1, 4]); print(len(fig.to_svg()))"
```

## 2. Pre-PR Verification Checklist

Run the checks relevant to the layers you touched before opening a pull request. CI enforces these gates on every PR.

### Rust Workspace, Slim Builds, and Visual Consistency

```bash
# Formatting and lints
cargo fmt --all --check
cargo clippy --workspace --all-targets

# Core visual consistency suite (must pass with zero hash drift)
cargo test -p plotato --test visual_consistency

# Workspace tests (excluding plotato-py which links Python)
cargo test --workspace --exclude plotato-py

# Slim CPU-only invariant: zero wgpu/naga/gpui under --no-default-features
cargo test --no-default-features -p plotato-render-wgpu -p plotato -p plotato-ffi -p plotato-mcp
for pkg in plotato-core plotato-geo plotato-style plotato-layout \
           plotato-export-svg plotato-export-pdf plotato-export-typst \
           plotato-render-wgpu plotato plotato-ffi; do
  if cargo tree -p "$pkg" --no-default-features --prefix none | grep -Eq '^(wgpu|naga|gpui)[ -]'; then
    echo "ERROR: GPU dependency leaked into slim build of $pkg"
    exit 1
  fi
done

# WebAssembly target check
cargo check --target wasm32-unknown-unknown -p plotato-wasm
```

### Repository CI Guards

```bash
# Full-signature C99 ABI parity (crates/plotato-ffi <-> include/plotato.h == r/src/plotato.h)
python3 scripts/check_ffi_header.py

# Production LOC file-size ratchet (new files <= 800 production LOC; no monolith growth)
python3 scripts/check_file_sizes.py

# Multi-language docstring quality gate (0 regressions against .github/docstring_baseline.json)
python3 scripts/check_docstrings.py

# Execute a deterministic sample of Python docstring examples in isolated headless temp dirs
python3 scripts/check_docstrings.py --run-examples --run-examples-sample 30

# Cross-language API parity & PyO3 type stub freshness
python3 scripts/check_api_parity.py
python3 scripts/generate_pyi_stub.py --check
```

### Python Lint, Format, and Tests

```bash
ruff check python/ scripts/ tests/
ruff format --check python/ scripts/ tests/
pytest -n auto tests/python/
```

### Documentation Website (`website/`)

```bash
npm --prefix website run build
npm --prefix website run check:links
```

## 3. Adding a New Plot Type via `PlotRecipe` and `DisplayList`

Do **not** add a new `SeriesSpec` variant across five separate backend crates when your plot can be expressed with 2D vector and raster primitives. Instead, implement `plotato::PlotRecipe` to emit a validated `DisplayList` once. All five backends (SVG, PDF, Typst, CPU/WGPU raster, and interactive HTML) paint `DisplayList` natively.

### Step-by-Step in Rust

1. **Define a recipe struct** holding validated inputs and style options.
2. **Implement `plotato::PlotRecipe`** using `DisplayListBuilder` and the read-only `RecipeContext` (which supplies the active `Theme`, `ctx.cycle_color()`, `ctx.cycle_color_offset(k)`, `axes_id`, `series_index`, and axis limits):

```rust
use plotato::{
    DisplayList, DisplayListBuilder, FillStyle, PlotRecipe, RecipeContext, StrokeStyle, subplots,
};

pub struct ErrorBandRecipe {
    pub x: Vec<f64>,
    pub low: Vec<f64>,
    pub high: Vec<f64>,
    pub mid: Vec<f64>,
}

impl PlotRecipe for ErrorBandRecipe {
    fn emit(&self, ctx: &RecipeContext<'_>) -> DisplayList {
        let color = ctx.cycle_color();
        let mut builder = DisplayListBuilder::new();

        // Build closed confidence band polygon (upper forward, lower reversed)
        let mut ring: Vec<[f64; 2]> = self
            .x
            .iter()
            .zip(&self.high)
            .map(|(&x, &y)| [x, y])
            .collect();
        ring.extend(self.x.iter().zip(&self.low).rev().map(|(&x, &y)| [x, y]));

        builder.polygon(ring, Some(FillStyle::solid(color.with_alpha(0.22))), None);

        let center: Vec<[f64; 2]> = self
            .x
            .iter()
            .zip(&self.mid)
            .map(|(&x, &y)| [x, y])
            .collect();
        builder.polyline(center, StrokeStyle::solid(color, 1.5));
        builder.build()
    }
}
```

3. **Attach the recipe to an axes**:

```rust
let mut fig = subplots(1, 1);
fig.axes(0).add_recipe(&recipe);
fig.save("band.svg")?;   // Also renders identically to .pdf, .typ, .png, .tiff, and .html
```

4. **Add multi-backend tests** verifying `DisplayList::validate()`, non-empty SVG/PDF/Typst/PNG output, and `FigureSpec` JSON round-trip serialization.
5. **Expose across language bindings** only when needed: expose the helper in `crates/plotato-py` (Python), `crates/plotato-ffi` + `include/plotato.h` + `r/src/plotato.h` (C99/Julia/R), and verify with `scripts/check_ffi_header.py` and `scripts/check_api_parity.py`.

## 4. Code, Docstring, Typing, and Error Hygiene Rules

### File Size and Modularity

- Keep every new production source file under **800 production LOC** (`scripts/check_file_sizes.py`).
- Production LOC excludes `tests/`, `benches/`, `examples/`, `tests.rs`, `*_tests.rs`, `*_test.rs`, and inline Rust `#[cfg(test)]` blocks.
- When splitting an existing grandfathered monolith, run `python3 scripts/check_file_sizes.py --update-baseline` to ratchet ceilings downward.

### Docstrings and Runnable Examples

- Public Python functions, classes, and methods use **NumPy-style docstrings** documenting every parameter, return value, and (for plotting and domain modules) a self-contained runnable `Examples` block that imports `plotato` and avoids toy placeholder literals (`[0, 1, 2]`, `[1, 2, 3]`, `...`).
- Public Rust items in `crates/plotato`, `crates/plotato-core/src/spec`, and `#[pyfunction]` items in `crates/plotato-py` require `///` rustdoc comments.
- Exported Julia symbols (`julia/src/`) require `"""..."""` docstrings; exported R functions (`r/NAMESPACE`) require matching `.Rd` files in `r/man/` documenting all formals.
- `.github/docstring_baseline.json` is at `0` violations across all languages; PRs must introduce zero regressions.

### Python Typing Hygiene

- Keep `from __future__ import annotations` at the top of every Python module under `python/plotato/`.
- Prefer concrete types and shared aliases from `python/plotato/_typing.py` over bare `Any` on public signatures.
- When a parameter legitimately accepts dynamic input (`Any`), document its accepted forms thoroughly in the docstring `Parameters` section.
- Regenerate `python/plotato/_plotato.pyi` whenever PyO3 signatures change (`python3 scripts/generate_pyi_stub.py`).

### Error Handling and Panic Safety

- **Python**: Never write bare `except:` or silently swallow backend/handle errors with `except Exception: pass`. Narrow exception handlers to the specific exception types expected (`ImportError`, `ValueError`, `TypeError`, `KeyError`, `AttributeError`) and surface actionable error messages.
- **Rust**: Avoid `.unwrap()` and `.expect()` in production code paths (especially binary/file parsers in `plotato-geo`, mutex locks, and FFI/PyO3 boundaries). Propagate typed errors (`CoreError`, `GeoError`, `PlotatoError`) across crates, convert PyO3 errors cleanly to `PyErr`, and catch/report errors via `plotato_last_error()` across the C99 FFI boundary so FFI callers never encounter an unwind panic.

### Pull Request Hygiene

- Keep PRs scoped to a single feature, fix, or refactoring wave.
- Do not commit temporary files, local paths, machine-specific environment names, or unapproved visual baseline changes.
- Reference any related issue and summarize the verification commands you ran in the PR description.
