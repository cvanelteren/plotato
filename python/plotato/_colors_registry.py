"""Custom colormap, cycle, named color, and font registration helpers."""

from __future__ import annotations

import logging

import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from ._colors_cmap import Colormap
from ._colors_convert import rgba_to_hex, to_rgba
from ._colors_cycle import Cycle
from ._colors_data import (
    _CUSTOM_CMAPS,
    _CUSTOM_COLORS,
    _CUSTOM_CYCLES,
    _CUSTOM_FONTS,
)

_LOGGER = logging.getLogger("plotato")


def register_cmaps(
    cmaps_dict_or_list: Mapping[str, object] | Sequence[Colormap],
) -> None:
    """Register custom colormaps in the global ``_CUSTOM_CMAPS`` registry.

    Parameters
    ----------
    cmaps_dict_or_list : Mapping[str, object] or Sequence[Colormap]
        Mapping of ``{name: Colormap_or_spec}`` or sequence of named
        ``Colormap`` instances to register globally.

    Raises
    ------
    TypeError
        If ``cmaps_dict_or_list`` is neither a mapping nor a sequence of
        ``Colormap`` instances.
    """
    if isinstance(cmaps_dict_or_list, Mapping):
        items = cmaps_dict_or_list.items()
    elif isinstance(cmaps_dict_or_list, Sequence) and not isinstance(
        cmaps_dict_or_list, (str, bytes)
    ):
        items = [
            (cm.base_name if hasattr(cm, "base_name") else cm.name, cm)
            for cm in cmaps_dict_or_list
        ]
    else:
        raise TypeError(
            "register_cmaps expects a dict or sequence of Colormap instances"
        )

    for name, spec in items:
        cm = spec if isinstance(spec, Colormap) else Colormap(spec)
        cm.base_name = str(name)
        cm.name = f"{cm.base_name}_r" if cm.reverse else cm.base_name
        _CUSTOM_CMAPS[str(name)] = cm


def register_cycles(
    cycles_dict_or_list: Mapping[str, object] | Sequence[Cycle],
) -> None:
    """Register custom color cycles in the global ``_CUSTOM_CYCLES`` registry.

    Parameters
    ----------
    cycles_dict_or_list : Mapping[str, object] or Sequence[Cycle]
        Mapping of ``{name: Cycle_or_spec}`` or sequence of named ``Cycle``
        instances to register globally.

    Raises
    ------
    TypeError
        If ``cycles_dict_or_list`` is neither a mapping nor a sequence of
        ``Cycle`` instances.
    """
    if isinstance(cycles_dict_or_list, Mapping):
        items = cycles_dict_or_list.items()
    elif isinstance(cycles_dict_or_list, Sequence) and not isinstance(
        cycles_dict_or_list, (str, bytes)
    ):
        items = [(cyc.name, cyc) for cyc in cycles_dict_or_list]
    else:
        raise TypeError("register_cycles expects a dict or sequence of Cycle instances")

    for name, spec in items:
        cyc = spec if isinstance(spec, Cycle) else Cycle(spec)
        cyc.name = str(name)
        _CUSTOM_CYCLES[str(name)] = cyc


def register_colors(colors_dict: Mapping[str, object]) -> None:
    """Register custom named colors in the global ``_CUSTOM_COLORS`` registry.

    Parameters
    ----------
    colors_dict : Mapping[str, object]
        Mapping from lowercase color name to any color specification accepted
        by ``to_rgba``.

    Raises
    ------
    TypeError
        If ``colors_dict`` is not a ``Mapping``.
    """
    if not isinstance(colors_dict, Mapping):
        raise TypeError("register_colors expects a dict mapping names to color specs")
    for name, spec in colors_dict.items():
        rgba = to_rgba(spec)
        hex_col = rgba_to_hex(rgba, include_alpha=(rgba[3] < 1.0))
        _CUSTOM_COLORS[str(name).strip().lower()] = hex_col


def _extract_font_name(font_path: Path) -> str:
    """Extract family name from a `.ttf`/`.otf` file, falling back to filename stem."""
    try:
        if font_path.stat().st_size > 0:
            from PIL import ImageFont

            family, _style = ImageFont.truetype(str(font_path)).getname()
            if family and family.strip():
                return family.strip()
    except (ImportError, OSError, AttributeError, TypeError, ValueError) as _exc:
        _LOGGER.debug(
            "_colors_registry._extract_font_name: suppressed %s: %s",
            type(_exc).__name__,
            _exc,
        )
    return font_path.stem


def register_fonts(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]] | None = None,
) -> list[str]:
    """Discover ``.ttf``/``.otf`` font files in ``path`` (or ``~/.ultraplot/fonts/``) and register them.

    Parameters
    ----------
    path : str, os.PathLike[str], Sequence[str | os.PathLike[str]], or None, optional
        File path, directory path, or sequence of paths to scan recursively for
        TrueType/OpenType fonts. Defaults to ``~/.ultraplot/fonts`` when ``None``.

    Returns
    -------
    list[str]
        Ordered list of discovered font family names added to ``_CUSTOM_FONTS``.
    """
    if path is None:
        roots = [Path.home() / ".ultraplot" / "fonts"]
    elif isinstance(path, (str, os.PathLike)):
        roots = [Path(os.path.expanduser(os.fspath(path)))]
    else:
        roots = [Path(os.path.expanduser(os.fspath(p))) for p in path]

    discovered_files: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        if root.is_file():
            if root.suffix.lower() in (".ttf", ".otf"):
                discovered_files.append(root)
        elif root.is_dir():
            for fpath in sorted(root.rglob("*")):
                if fpath.is_file() and fpath.suffix.lower() in (".ttf", ".otf"):
                    discovered_files.append(fpath)

    discovered_names: list[str] = []
    seen_names: set[str] = set()
    for fpath in discovered_files:
        name = _extract_font_name(fpath)
        _CUSTOM_FONTS[name] = str(fpath)
        _CUSTOM_FONTS.setdefault(name.lower(), str(fpath))
        if name not in seen_names:
            seen_names.add(name)
            discovered_names.append(name)

    return discovered_names
