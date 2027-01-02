"""Built-in Apache-2.0 scientific SVG icon registry and user-icon discovery.

Plotato ships a curated set of minimal Apache-2.0 scientific and editorial
vector icons and automatically discovers custom read-only ``.svg`` files from
``$PLOTATO_ICON_DIR`` or ``$XDG_CONFIG_HOME/plotato/icons/`` (falling back to
``~/.config/plotato/icons/``).

Examples
--------
>>> import plotato as plt
>>> names = plt.list_icons()
>>> assert "sun" in names and "dna" in names
>>> svg = plt.get_icon_svg("sun")
>>> assert "<svg" in svg
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from ._icons_builtin import BUILTIN_ICONS

_LOGGER = logging.getLogger("plotato")
_USER_REGISTERED_ICONS: dict[str, str] = {}


def _normalize_icon_name(name: str) -> str:
    norm = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    if not norm:
        raise ValueError("Icon name must be a non-empty string")
    if "/" in norm or "\\" in norm or ".." in norm or norm.startswith("."):
        raise ValueError(
            f"Invalid icon name {name!r}: path separators and '..' are not allowed"
        )
    return norm


def user_icon_dirs() -> list[Path]:
    """Return candidate directories searched for user-installed ``.svg`` icons.

    Checks ``$PLOTATO_ICON_DIR`` first (when set), then
    ``$XDG_CONFIG_HOME/plotato/icons`` (falling back to
    ``~/.config/plotato/icons``).

    Returns
    -------
    list of Path
        Ordered list of candidate icon directories (may not exist on disk).

    Examples
    --------
    >>> from plotato.icons import user_icon_dirs
    >>> dirs = user_icon_dirs()
    >>> assert len(dirs) >= 1
    """
    dirs: list[Path] = []
    env_dir = os.environ.get("PLOTATO_ICON_DIR", "").strip()
    if env_dir:
        dirs.append(Path(env_dir).expanduser())
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    default_dir = base / "plotato" / "icons"
    if default_dir not in dirs:
        dirs.append(default_dir)
    return dirs


def _discover_user_icon_files() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for directory in user_icon_dirs():
        if not directory.is_dir():
            continue
        try:
            resolved_dir = directory.resolve(strict=True)
            entries = sorted(directory.iterdir())
        except OSError as exc:
            _LOGGER.debug("Skipping unreadable icon directory %s: %s", directory, exc)
            continue
        for entry in entries:
            if entry.suffix.lower() != ".svg":
                continue
            try:
                resolved_entry = entry.resolve(strict=True)
            except OSError as exc:
                _LOGGER.debug("Skipping unreadable icon entry %s: %s", entry, exc)
                continue
            try:
                resolved_entry.relative_to(resolved_dir)
            except ValueError:
                _LOGGER.debug(
                    "Skipping icon symlink escaping icon directory: %s -> %s",
                    entry,
                    resolved_entry,
                )
                continue
            if not resolved_entry.is_file():
                continue
            stem = entry.stem.strip().lower().replace("-", "_").replace(" ", "_")
            if stem and stem not in found:
                found[stem] = resolved_entry
    return found


def list_icons(*, include_user: bool = True) -> list[str]:
    """List available Plotato vector icon names.

    Parameters
    ----------
    include_user : bool, default True
        When ``True``, include icons registered via :func:`register_icon` and
        ``.svg`` files discovered in ``~/.config/plotato/icons/`` (or
        ``$PLOTATO_ICON_DIR``).

    Returns
    -------
    list of str
        Sorted list of available icon names.

    Examples
    --------
    >>> import plotato as plt
    >>> icons = plt.list_icons(include_user=False)
    >>> fig, ax = plt.subplots()
    >>> _ = ax.add_icon(icons[0], xy=(0.5, 0.5), size=18.0, transform=ax.transAxes)
    >>> assert "sun" in icons and "flask" in icons
    """
    names: set[str] = set(BUILTIN_ICONS.keys())
    if include_user:
        names.update(_USER_REGISTERED_ICONS.keys())
        names.update(_discover_user_icon_files().keys())
    return sorted(names)


def get_icon_svg(name: str) -> str:
    """Resolve an icon name to its SVG XML markup.

    Resolution priority:
    1. Runtime registrations added via :func:`register_icon`.
    2. User ``.svg`` files in ``$PLOTATO_ICON_DIR`` or
       ``~/.config/plotato/icons/``.
    3. Built-in Apache-2.0 Plotato scientific icons.

    Parameters
    ----------
    name : str
        Icon identifier (case-insensitive; hyphens and spaces map to
        underscores).

    Returns
    -------
    str
        SVG XML document string.

    Examples
    --------
    >>> import plotato as plt
    >>> markup = plt.get_icon_svg("dna")
    >>> fig, ax = plt.subplots()
    >>> _ = ax.add_svg(markup, xy=(0.5, 0.5), size=18.0, transform=ax.transAxes)
    >>> assert markup.startswith("<svg") and "<path" in fig.to_svg()
    """
    key = _normalize_icon_name(name)
    if key in _USER_REGISTERED_ICONS:
        return _USER_REGISTERED_ICONS[key]
    user_files = _discover_user_icon_files()
    if key in user_files:
        return user_files[key].read_text(encoding="utf-8")
    if key in BUILTIN_ICONS:
        return BUILTIN_ICONS[key]
    raise KeyError(
        f"Unknown Plotato icon {name!r}. Call plotato.list_icons() to inspect "
        f"available built-in and user icons."
    )


def register_icon(name: str, svg_or_path: str | os.PathLike[str]) -> str:
    """Register a custom vector SVG icon in memory for ``ax.add_icon()``.

    Parameters
    ----------
    name : str
        Icon identifier under which the SVG will be registered.
    svg_or_path : str or os.PathLike
        Inline SVG XML markup (containing ``<svg``) or a filesystem path to an
        existing ``.svg`` file.

    Returns
    -------
    str
        Normalized icon name stored in the registry.

    Examples
    --------
    >>> import plotato as plt
    >>> key = plt.register_icon(
    ...     "custom_ring",
    ...     '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8" fill="none" stroke="currentColor"/></svg>',
    ... )
    >>> assert key in plt.list_icons()
    >>> _ = plt.unregister_icon(key)
    """
    key = _normalize_icon_name(name)
    if isinstance(svg_or_path, os.PathLike):
        svg_text = Path(svg_or_path).read_text(encoding="utf-8")
    else:
        raw = str(svg_or_path).strip()
        if "<svg" in raw.lower():
            svg_text = raw
        else:
            candidate = Path(raw)
            if candidate.is_file():
                svg_text = candidate.read_text(encoding="utf-8")
            else:
                raise ValueError(
                    "register_icon() expects inline SVG markup containing '<svg' "
                    f"or an existing .svg file path, got {svg_or_path!r}"
                )
    if "<svg" not in svg_text.lower():
        raise ValueError(
            f"Icon {name!r} content does not appear to contain an <svg> element"
        )
    _USER_REGISTERED_ICONS[key] = svg_text
    return key


def unregister_icon(name: str) -> bool:
    """Remove a previously registered runtime icon from memory.

    Parameters
    ----------
    name : str
        Registered icon name to remove.

    Returns
    -------
    bool
        ``True`` if a runtime registration was removed, ``False`` otherwise.

    Examples
    --------
    >>> import plotato as plt
    >>> svg_src = '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/></svg>'
    >>> key = plt.register_icon("temp_dot", svg_src)
    >>> removed = plt.unregister_icon(key)
    >>> assert removed is True
    """
    key = _normalize_icon_name(name)
    return _USER_REGISTERED_ICONS.pop(key, None) is not None


def _try_resolve_icon_name(name: str) -> str | None:
    """Return icon SVG XML if ``name`` matches a registered, user, or built-in icon."""
    try:
        key = _normalize_icon_name(name)
    except ValueError:
        return None
    if key in _USER_REGISTERED_ICONS:
        return _USER_REGISTERED_ICONS[key]
    user_files = _discover_user_icon_files()
    if key in user_files:
        return user_files[key].read_text(encoding="utf-8")
    return BUILTIN_ICONS.get(key)


__all__ = [
    "BUILTIN_ICONS",
    "get_icon_svg",
    "list_icons",
    "register_icon",
    "unregister_icon",
    "user_icon_dirs",
]
