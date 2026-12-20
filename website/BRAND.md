# plotato Brand & Website Style Guide

> **Serious plots. Silly name.**
> *Runs on a potato.*

## Source Assets (`website/assets/`)
- **`assets/plotato_logo.png`** — Official high-res (`1254×1254` RGBA) sprinting Plotato mascot with sprout leaves, terracotta sneakers, and teal spline data trail.
  - Web exports in `public/images/`: `plotato_logo.png` (`512×512`), `plotato_logo_sm.png` (`128×128`, navbar & footer), `favicon.png` (`64×64`).
- **`assets/Plotato-Jump.gif`** — Official looping (`416×416`, 108 frames) animated mascot leaping over a teal data peak with a rainbow plot-line trail.
  - Web export in `public/images/plotato_jump.gif` (used in Hero lockup & Benchmarks section, with `prefers-reduced-motion` fallback to static `plotato_logo.png`).

## Color Palette (`src/styles/tokens.css`)
Derived directly from the Plotato mascot artwork as the warm Rust-native mirror twin to UltraPlot's Obsidian-Spruce + Mineral Teal palette:

| Role | Token | Hex | Mascot Source |
|---|---|---|---|
| Hero / Footer Stage | `--stage` / `--stage-2` | `#14100d` / `#2c1e13` | Espresso ink outline (`#36241d`) |
| Page Canvas | `--bg` / `--bg-elevated` | `#110e0c` / `#191411` | Deep roasted charcoal |
| Primary Accent | `--accent` / `--accent-hover` | `#ebb04d` / `#f7c971` | Golden potato skin & amber iris |
| Secondary Accent | `--sec-advanced` / `--stage-teal` | `#28b7b4` | Teal spline data trail (bridges to UltraPlot) |
| Guide Accent | `--sec-guide` | `#d95840` | Terracotta running sneakers |
| Reference Accent | `--sec-ref` | `#9ec165` | Top sprout leaf sage |

## Typography & Layout Composition
- **Fonts**: `Newsreader Variable` (editorial display/headings), `Inter Variable` (body/UI), `JetBrains Mono Variable` (code/metrics).
- **Left-Centered Mirror of UltraPlot**:
  - Hero stage anchors the 4-lane animated plot-icon stream on the **left** (`26% 52%` spotlight + right-to-left studio fade) with the mascot + title + `pip`/`cargo`/`julia` install box on the **right**.
  - Editorial sections (`.plt-split`) place primary prose, cards, benchmarks, and diagrams **left-centered** (`minmax(0, 1fr) 230px`) with serif `<h2>` headings on the right rail.
  - Documentation pages (`DocsLayout.astro`) keep prose **left-centered** with the sidebar navigation on the right.
