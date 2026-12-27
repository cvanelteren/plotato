# Curated Sanzo Wada and Perceptual Editorial Palettes

Plotato ships a native Rust palette registry combining curated combinations inspired by
Sanzo Wada's *A Dictionary of Color Combinations* (`wada_*`) with perceptually balanced
editorial palettes (`editorial_*`). Every palette works directly as both a continuous
colormap (`cmap="wada_sunset"`, `cmap="wada_terra_r"`) and a discrete series color cycle
(`cycle="wada_kyoto"`, `rc["cycle"] = "editorial_classic"`).

## Discovery in Python

```python
import numpy as np
import plotato as plt

# List all curated palettes, or filter by collection, kind, and CVD safety
safe_wada = plt.palettes.list_palettes(
    collection="sanzo_wada",
    kind="discrete",
    colorblind_safe=True,
)
info = plt.palettes.get_palette("wada_kyoto")
print(info.colors, info.colorblind_safe, info.min_delta_e_cvd, info.min_contrast_white)

# Attribute access via curated collection namespaces
kyoto = plt.palettes.wada.kyoto
classic = plt.palettes.editorial.classic

# Direct use in plots and colormaps with realistic scientific data
t = np.linspace(0.0, 4.0 * np.pi, 240)
ys = np.column_stack([np.sin(t + k * 0.55) * np.exp(-0.08 * t) for k in range(4)])

gx = np.linspace(-2.5, 2.5, 80)
gy = np.linspace(-2.0, 2.0, 64)
X, Y = np.meshgrid(gx, gy)
grid = (
    np.exp(-0.4 * ((X - 0.6) ** 2 + Y ** 2))
    - 0.7 * np.exp(-0.5 * ((X + 0.8) ** 2 + (Y + 0.4) ** 2))
)

fig, axs = plt.subplots(1, 2, refwidth=3.1, share=False)
axs[0].plot(t, ys, cycle="wada_kyoto", linewidth=1.8)
axs[0].format(
    xlabel="Time ($t$, s)",
    ylabel="Amplitude ($y$)",
    title="Sanzo Wada discrete cycle (wada_kyoto)",
)
m = axs[1].imshow(grid, cmap="wada_sunset", extent=(-2.5, 2.5, -2.0, 2.0), origin="lower")
axs[1].colorbar(m, loc="r", label="Potential ($\\Phi$)")
axs[1].format(
    xlabel="Position ($x$)",
    ylabel="Position ($y$)",
    title="Sequential colormap (wada_sunset)",
)
fig.save("wada_palettes.svg")

# Render a visual palette swatch overview
swatch_fig = plt.palettes.show_palettes(collection="sanzo_wada")
swatch_fig.save("wada_swatches.svg")
```

## Discovery in Rust

```rust
use plotato_style::{ColorCycle, Colormap, all_palettes, lookup_palette};

let kyoto = lookup_palette("wada_kyoto").unwrap();
let metrics = kyoto.metrics();
assert!(metrics.colorblind_safe);

let cycle = ColorCycle::by_name("wada_kyoto").unwrap();
let cmap = Colormap::by_name("wada_sunset_r").unwrap();
assert!(!all_palettes().is_empty());
```

## Palette Catalog

### Sanzo Wada Collection (`collection="sanzo_wada"`)

- Discrete: `wada_kyoto`, `wada_persimmon`, `wada_moss`, `wada_carmine`, `wada_indigo`,
  `wada_matcha`, `wada_sakura`, `wada_ocean`, `wada_autumn`, `wada_porcelain`, `wada_mineral`
- Sequential: `wada_sunset`, `wada_fjord`
- Diverging: `wada_terra`, `wada_bamboo`

### Editorial Perceptual Collection (`collection="editorial"`)

- Discrete: `editorial_classic`, `editorial_muted`, `editorial_vivid`
- Sequential: `editorial_earth`, `editorial_slate`
- Diverging: `editorial_diverging`

## Accessibility Metadata

Every `PaletteInfo` reports live physiological metrics computed in `plotato-style::cvd`:

- `colorblind_safe`: evaluated across full Protanopia, Deuteranopia, and Tritanopia using
  Machado, Oliveira & Fernandes (2009) linear-RGB matrices and CIE D65 CIEDE2000 distances.
- `min_delta_e_normal`, `min_delta_e_protanopia`, `min_delta_e_deuteranopia`,
  `min_delta_e_tritanopia`: exact CIEDE2000 separation floors.
- `min_contrast_white`, `max_contrast_white`, `min_contrast_dark`, `max_contrast_dark`:
  exact WCAG 2.1 luminance contrast ratios on light (`#ffffff`) and dark (`#181a1f`) canvases.
