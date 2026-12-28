"""Font discovery, registration, and visual font showcase utilities."""

from __future__ import annotations

import logging

import os
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import _plotato as _native
from ._demos_catalog import _FALLBACK_FONTS
from ._demos_swatches import _ensure_grid
from .axes import Axes
from .figure import AxesGrid, Figure, subplots

_LOGGER = logging.getLogger("plotato")


def _discover_system_fonts() -> list[str]:
    """Query installed font families via `fc-list`, falling back to built-in stack."""
    fc_list = shutil.which("fc-list")
    if fc_list is not None:
        try:
            proc = subprocess.run(
                [fc_list, ":", "family"],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                seen: set[str] = set()
                families: list[str] = []
                for line in proc.stdout.splitlines():
                    for part in line.split(","):
                        name = part.strip()
                        if name and name not in seen:
                            seen.add(name)
                            families.append(name)
                if families:
                    return sorted(families, key=str.lower)
        except (OSError, subprocess.SubprocessError, ValueError) as _exc:
            _LOGGER.debug(
                "_demos_fonts._discover_system_fonts: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )
    return list(_FALLBACK_FONTS)


def _filter_fonts_by_family(installed: Sequence[str], family: str) -> list[str]:
    fam = family.strip().lower()
    keywords_map: dict[str, tuple[str, ...]] = {
        "sans": (
            "sans",
            "helvetica",
            "arial",
            "noto sans",
            "liberation sans",
            "ubuntu",
            "inter",
        ),
        "sans-serif": (
            "sans",
            "helvetica",
            "arial",
            "noto sans",
            "liberation sans",
            "ubuntu",
            "inter",
        ),
        "serif": (
            "serif",
            "times",
            "georgia",
            "garamond",
            "palatino",
            "schola",
            "termes",
            "pagella",
            "bonum",
        ),
        "monospace": (
            "mono",
            "courier",
            "consolas",
            "fira code",
            "jetbrains",
            "hack",
            "cursor",
            "source code",
        ),
        "mono": (
            "mono",
            "courier",
            "consolas",
            "fira code",
            "jetbrains",
            "hack",
            "cursor",
            "source code",
        ),
        "cursive": ("cursive", "script", "chorus", "comic"),
        "fantasy": ("fantasy", "display", "adventor", "impact"),
    }
    terms = keywords_map.get(fam, (fam,))
    matched = [f for f in installed if any(t in f.lower() for t in terms)]
    if fam in ("sans", "sans-serif"):
        matched = [
            f for f in matched if "mono" not in f.lower() and "serif" not in f.lower()
        ]
    return matched


def show_fonts(
    *fonts: str,
    family: str | None = None,
    **kwargs: Any,
) -> tuple[Figure, AxesGrid]:
    """Inspect installed system fonts (via ``fc-list`` or fallback) and showcase text and mathtext.

    Parameters
    ----------
    *fonts : str
        Optional explicit font family names to preview.
    family : {'sans', 'sans-serif', 'serif', 'monospace', 'mono', 'cursive', 'fantasy'}, optional
        Generic font family filter used when no explicit font names are passed.
    **kwargs : Any
        Layout keyword arguments forwarded to :func:`~plotato.subplots` (plus optional
        ``include`` filter, ``refwidth``, ``ref_aspect``, and ``title``).

    Returns
    -------
    tuple of (Figure, AxesGrid)
        Font and mathtext specimen figure and single-element axes grid.

    Examples
    --------
    >>> import plotato as plt
    >>> fig, axs = plt.show_fonts("DejaVu Sans", "DejaVu Serif")
    >>> svg = fig.to_svg()
    >>> assert len(axs) == 1 and "<svg" in svg
    """
    installed = _discover_system_fonts()
    installed_low = {f.lower(): f for f in installed}
    include = kwargs.pop("include", None)
    if not fonts and include is not None:
        fonts = (include,) if isinstance(include, str) else tuple(include)

    if fonts:
        selected = [
            installed_low.get(str(f).strip().lower(), str(f).strip()) for f in fonts
        ]
        source_label = "Requested Fonts"
    elif family is not None:
        selected = _filter_fonts_by_family(installed, family)
        if not selected:
            selected = list(_FALLBACK_FONTS[:6])
        source_label = f"Family: {family}"
    else:
        preferred = (
            "Helvetica",
            "DejaVu Sans",
            "DejaVu Serif",
            "DejaVu Sans Mono",
            "Liberation Sans",
            "Liberation Serif",
            "Liberation Mono",
            "Noto Sans",
            "Noto Serif",
            "Ubuntu",
        )
        picked = [
            installed_low[p.lower()] for p in preferred if p.lower() in installed_low
        ]
        for fam_name in installed:
            if len(picked) >= 8:
                break
            if fam_name not in picked:
                picked.append(fam_name)
        selected = picked or list(_FALLBACK_FONTS[:8])
        source_label = f"System Fonts ({len(installed)} detected)"

    selected = selected[:10]
    refwidth = kwargs.pop("refwidth", 6.4)
    ref_aspect = kwargs.pop("ref_aspect", 1.35)
    title = kwargs.pop("title", f"Plotato Font & Mathtext Showcase — {source_label}")

    fig, ax = subplots(1, 1, refwidth=refwidth, ref_aspect=ref_aspect, **kwargs)
    assert isinstance(ax, Axes)

    rows: list[tuple[str, float, str]] = []
    for fname in selected:
        status = "installed" if fname.lower() in installed_low else "fallback"
        rows.append(
            (f"{fname} [{status}]: AaBbCc 0123456789 αβγδ ± ≤ ≥ ≈", 8.5, "#22252a")
        )

    rows.extend(
        [
            ("10.6 pt Suptitle: Scientific Publication Typography", 10.6, "#000000"),
            (
                r"Mathtext: $E = mc^2$, $\alpha + \beta = \gamma$, $\Delta \lambda \approx 10^{-3}$",
                9.2,
                "#c85a32",
            ),
            (
                r"Calculus & Relations: $\int_0^\infty f(x)\,dx \le \sum_{i=1}^n x_i$",
                9.2,
                "#2a7b76",
            ),
        ]
    )

    n = len(rows)
    for idx, (text_str, fsize, col) in enumerate(rows):
        y = 1.0 - (idx + 0.7) / float(n + 0.4)
        ax.text(0.03, y, text_str, fontsize=fsize, color=col, ha="left")

    ax.format(
        xlim=(0.0, 1.0),
        ylim=(0.0, 1.0),
        xticks=[],
        yticks=[],
        spines="all",
        title=title,
        margin=0.0,
    )
    return fig, _ensure_grid(ax)


def register_fonts(
    *paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    default: bool = False,
) -> int:
    """Register `.ttf`/`.otf`/`.ttc` font files or directories with Plotato's native Rust font registry.

    Parameters
    ----------
    *paths : path-like or sequence of path-like
        Font files or directories to scan recursively and register.
    default : bool, optional
        If ``True`` (or if no ``paths`` are supplied), also scan standard user font
        directories (``~/.plotato/fonts`` and ``~/.ultraplot/fonts``) when present.

    Returns
    -------
    int
        Total number of newly registered font files.
    """
    explicit: list[Path] = []
    for item in paths:
        if isinstance(item, (str, os.PathLike)):
            explicit.append(Path(os.path.expanduser(os.fspath(item))))
        elif isinstance(item, Sequence):
            for sub in item:
                explicit.append(Path(os.path.expanduser(os.fspath(sub))))
        else:
            raise TypeError(
                f"register_fonts expects path-like arguments, got {type(item).__name__}"
            )

    total = 0
    for p in explicit:
        if p.is_dir():
            total += int(_native.register_font_dir(str(p)))
        else:
            total += int(_native.register_font_file(str(p)))

    if default or not explicit:
        for default_dir in (
            Path.home() / ".plotato" / "fonts",
            Path.home() / ".ultraplot" / "fonts",
        ):
            if default_dir.is_dir():
                total += int(_native.register_font_dir(str(default_dir)))

    return total
