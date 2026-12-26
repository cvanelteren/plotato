"""Curated Sanzo Wada and perceptually balanced editorial palettes for Plotato.

Every palette is backed by Plotato's native Rust colormap and color-cycle registry
and includes exact WCAG 2.1 contrast and Machado (2009) + CIEDE2000 color-vision-
deficiency (CVD) safety metadata.

Examples
--------
>>> import plotato as plt
>>> plt.palettes.list_palettes(collection="sanzo_wada", colorblind_safe=True)
>>> info = plt.palettes.get_palette("wada_kyoto")
>>> fig, ax = plt.subplots()
>>> ax.plot([0, 1, 2], [1, 2, 3], cycle="wada_kyoto")
>>> ax.imshow([[0, 1], [2, 3]], cmap="wada_sunset")
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ._plotato import (
    available_palettes as _rust_available_palettes,
    curated_palettes_metadata as _rust_curated_palettes_metadata,
    palette_info as _rust_palette_info,
)
from .colors import Colormap, Cycle


@dataclass(frozen=True)
class PaletteInfo:
    """Metadata and perceptual accessibility summary for a curated Plotato palette."""

    name: str
    display_name: str
    collection: str
    kind: str
    source: str
    description: str
    colors: tuple[str, ...]
    colorblind_safe: bool
    min_delta_e_normal: float
    min_delta_e_protanopia: float
    min_delta_e_deuteranopia: float
    min_delta_e_tritanopia: float
    min_contrast_white: float
    max_contrast_white: float
    min_contrast_dark: float
    max_contrast_dark: float

    @classmethod
    def _from_dict(cls, data: dict[str, Any]) -> PaletteInfo:
        return cls(
            name=str(data["name"]),
            display_name=str(data["display_name"]),
            collection=str(data["collection"]),
            kind=str(data["kind"]),
            source=str(data["source"]),
            description=str(data["description"]),
            colors=tuple(str(c) for c in data["colors"]),
            colorblind_safe=bool(data["colorblind_safe"]),
            min_delta_e_normal=float(data["min_delta_e_normal"]),
            min_delta_e_protanopia=float(data["min_delta_e_protanopia"]),
            min_delta_e_deuteranopia=float(data["min_delta_e_deuteranopia"]),
            min_delta_e_tritanopia=float(data["min_delta_e_tritanopia"]),
            min_contrast_white=float(data["min_contrast_white"]),
            max_contrast_white=float(data["max_contrast_white"]),
            min_contrast_dark=float(data["min_contrast_dark"]),
            max_contrast_dark=float(data["max_contrast_dark"]),
        )

    @property
    def min_delta_e_cvd(self) -> float:
        """Worst-case minimum CIEDE2000 distance across protanopia, deuteranopia, and tritanopia."""
        return min(
            self.min_delta_e_protanopia,
            self.min_delta_e_deuteranopia,
            self.min_delta_e_tritanopia,
        )

    def to_colormap(self, reverse: bool = False) -> Colormap:
        """Return this palette as a Plotato `Colormap` (optionally reversed)."""
        return Colormap(f"{self.name}_r" if reverse else self.name)

    def to_cycle(self) -> Cycle:
        """Return this palette as a Plotato `Cycle`."""
        return Cycle(self.name)

    def to_dict(self) -> dict[str, Any]:
        """Serialize palette metadata to a plain dictionary."""
        return {
            "name": self.name,
            "display_name": self.display_name,
            "collection": self.collection,
            "kind": self.kind,
            "source": self.source,
            "description": self.description,
            "colors": list(self.colors),
            "colorblind_safe": self.colorblind_safe,
            "min_delta_e_normal": self.min_delta_e_normal,
            "min_delta_e_protanopia": self.min_delta_e_protanopia,
            "min_delta_e_deuteranopia": self.min_delta_e_deuteranopia,
            "min_delta_e_tritanopia": self.min_delta_e_tritanopia,
            "min_contrast_white": self.min_contrast_white,
            "max_contrast_white": self.max_contrast_white,
            "min_contrast_dark": self.min_contrast_dark,
            "max_contrast_dark": self.max_contrast_dark,
        }


def available_palettes() -> list[str]:
    """Return canonical names of all curated Sanzo Wada and editorial palettes."""
    return list(_rust_available_palettes())


def get_palette(name: str) -> PaletteInfo:
    """Look up a curated palette by name (case-insensitive, `-` and `_` accepted)."""
    return PaletteInfo._from_dict(_rust_palette_info(str(name)))


def list_palettes(
    *,
    collection: str | None = None,
    kind: str | None = None,
    colorblind_safe: bool | None = None,
) -> list[PaletteInfo]:
    """List curated palettes with optional filters for `collection`, `kind`, and `colorblind_safe`.

    Parameters
    ----------
    collection : {"sanzo_wada", "editorial"}, optional
        Filter by curated collection name.
    kind : {"discrete", "sequential", "diverging"}, optional
        Filter by semantic palette kind.
    colorblind_safe : bool, optional
        If True/False, filter by physiological CVD safety status.
    """
    items = [PaletteInfo._from_dict(d) for d in _rust_curated_palettes_metadata()]
    if collection is not None:
        col_norm = collection.strip().lower().replace("-", "_").replace(" ", "_")
        if col_norm == "wada":
            col_norm = "sanzo_wada"
        items = [p for p in items if p.collection == col_norm]
    if kind is not None:
        kind_norm = kind.strip().lower()
        items = [p for p in items if p.kind == kind_norm]
    if colorblind_safe is not None:
        want = bool(colorblind_safe)
        items = [p for p in items if p.colorblind_safe is want]
    return items


def show_palettes(
    *,
    collection: str | None = None,
    kind: str | None = None,
    colorblind_safe: bool | None = None,
    figsize: tuple[float, float] | None = None,
):
    """Render a swatch overview figure of curated Sanzo Wada and editorial palettes."""
    from .figure import subplots
    from .patches import Rectangle

    selected = list_palettes(
        collection=collection, kind=kind, colorblind_safe=colorblind_safe
    )
    if not selected:
        raise ValueError("no curated palettes match the requested filters")

    n = len(selected)
    eff_size = figsize or (7.2, max(2.2, 0.42 * n + 0.8))
    fig, ax = subplots(figsize=eff_size)
    ax.format(
        xlim=(0.0, 1.0),
        ylim=(-0.5, n - 0.5),
        grid=False,
        spines=False,
        xticks=[],
        yticks=[],
        title="Curated Sanzo Wada & Editorial Palettes",
    )

    for row_idx, pal in enumerate(selected):
        y = float(n - 1 - row_idx)
        n_cols = max(len(pal.colors), 1)
        swatch_x0 = 0.34
        swatch_w = 0.50
        step = swatch_w / n_cols
        for c_idx, hex_col in enumerate(pal.colors):
            ax.add_patch(
                Rectangle(
                    (swatch_x0 + c_idx * step, y - 0.32),
                    step * 0.94,
                    0.64,
                    facecolor=hex_col,
                    edgecolor="#333333",
                    linewidth=0.35,
                )
            )
        badge = "CVD-safe" if pal.colorblind_safe else "editorial"
        ax.text(
            0.32,
            y,
            pal.name,
            ha="right",
            va="center",
            fontsize=8.0,
            fontweight="bold",
        )
        ax.text(
            0.86,
            y,
            f"{pal.kind} ({badge})",
            ha="left",
            va="center",
            fontsize=7.2,
            color="#555555",
        )
    return fig


class _PaletteNamespace:
    """Attribute-accessible view over a filtered collection of curated palettes."""

    def __init__(self, collection: str) -> None:
        self._collection = collection

    def names(self) -> list[str]:
        return [p.name for p in list_palettes(collection=self._collection)]

    def __getattr__(self, key: str) -> PaletteInfo:
        candidates = [key]
        if self._collection == "sanzo_wada" and not key.startswith("wada_"):
            candidates.append(f"wada_{key}")
        elif self._collection == "editorial" and not key.startswith("editorial_"):
            candidates.append(f"editorial_{key}")
        for cand in candidates:
            try:
                info = get_palette(cand)
                if info.collection == self._collection:
                    return info
            except ValueError:
                pass
        raise AttributeError(
            f"no palette {key!r} in collection {self._collection!r}; available: {self.names()}"
        )

    def __dir__(self) -> list[str]:
        out = ["names"]
        prefix = "wada_" if self._collection == "sanzo_wada" else "editorial_"
        for name in self.names():
            out.append(name)
            if name.startswith(prefix):
                out.append(name[len(prefix) :])
        return sorted(set(out))


wada = _PaletteNamespace("sanzo_wada")
editorial = _PaletteNamespace("editorial")

__all__ = [
    "PaletteInfo",
    "available_palettes",
    "editorial",
    "get_palette",
    "list_palettes",
    "show_palettes",
    "wada",
]
