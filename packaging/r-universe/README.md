# R-universe Binary Distribution for `plotato`

This directory contains the registry manifest for publishing prebuilt R binary
packages (Linux, macOS arm64/x86_64, and Windows) on
`https://cvanelteren.r-universe.dev`.

## Setup

1. Create (or update) the repository `cvanelteren/cvanelteren.r-universe.dev`
   with `packages.json` from this directory at the repository root.
2. Install the [R-universe GitHub App](https://github.com/apps/r-universe) on
   `cvanelteren/cvanelteren.r-universe.dev`.
3. Whenever a tagged GitHub Release (`vX.Y.Z`) is published on
   `cvanelteren/plotato`, the `release.yml` workflow attaches slim CPU-only
   `libplotato_ffi` release archives (`plotato-ffi-vX.Y.Z-<os>-<arch>.tar.gz`
   and `.zip`).
4. R-universe automatically builds the `r/` subdirectory (`"subdir": "r"`)
   against the tagged release (`"branch": "*release"`). During the R-universe
   build (`R_UNIVERSE` is set), `r/configure` fetches the matching versioned
   `libplotato_ffi` asset (or falls back to Cargo from `crates.io`) and
   `r/src/install.libs.R` bundles the shared library cleanly with a relocatable
   `$ORIGIN` / `@loader_path` rpath.

## User Installation from R-universe

```r
install.packages(
  "plotato",
  repos = c("https://cvanelteren.r-universe.dev", "https://cloud.r-project.org")
)
```

## Local Relocatable Bundle Test

To test R-universe-style relocatable bundling locally without network access:

```sh
cargo build --release --no-default-features -p plotato-ffi
PLOTATO_LIB_DIR="$(pwd)/target/release" PLOTATO_R_BUNDLE_LIB=1 R CMD INSTALL r
```
