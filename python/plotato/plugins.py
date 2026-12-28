"""Unified thread-safe plugin registry and lazy ``entry_points`` discovery for Plotato.

Examples
--------
>>> import plotato as plt
>>> plt.register_recipe("mod_box", lambda: plt.DisplayList().rect(0.2, 0.2, 2.0, 1.5, facecolor="#2563eb"), overwrite=True)
>>> summary = plt.list_plugins()
>>> assert "mod_box" in summary["recipes"]
>>> _ = plt.unregister_recipe("mod_box")
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Callable
from typing import TYPE_CHECKING

from ._plugins_registry import (
    _ACTIVE_LOAD_GROUP,
    _CONTROL_REGISTRY,
    _CUSTOM_COLORMAP_NAMES,
    _CUSTOM_SCALE_NAMES,
    _GROUP_REGISTRATIONS as _GROUP_REGISTRATIONS,
    _LOADED_GROUPS,
    _LOCK,
    _PROJECTION_REGISTRY,
    _RECIPE_REGISTRY,
    _RUST_SCALE_ALIASES,
    PluginAPI,
    PluginLoadResult,
    _ControlPluginEntry,
    _ensure_default_plugins_loaded as _ensure_default_plugins_loaded,
    _escape_inline_script as _escape_inline_script,
    _evaluate_figure_custom_control as _evaluate_figure_custom_control,
    _format_plugin_load_errors as _format_plugin_load_errors,
    _inject_control_plugin_scripts as _inject_control_plugin_scripts,
    _norm_key,
    _prepare_custom_control_handler as _prepare_custom_control_handler,
    _ProjectionEntry,
    _RecipeEntry,
    _resolve_custom_control as _resolve_custom_control,
    _resolve_custom_projection as _resolve_custom_projection,
    _resolve_custom_scale_spec as _resolve_custom_scale_spec,
    _resolve_recipe as _resolve_recipe,
    _track_registration,
    _unregister_group_registrations,
    _wrap_figure_html_exports as _wrap_figure_html_exports,
    evaluate_custom_control,
)
from ._typing import ColormapLike

if TYPE_CHECKING:
    from .recipes import DisplayList, PlotRecipe
    from .scales import BaseScale


def register_recipe(
    name: str,
    recipe_or_factory: PlotRecipe
    | type[PlotRecipe]
    | Callable[..., PlotRecipe | DisplayList],
    *,
    overwrite: bool = False,
    description: str = "",
) -> None:
    """Register a custom plot recipe, recipe class, or recipe factory under ``name``.

    Parameters
    ----------
    name, description : str
        Case-insensitive recipe identifier and optional description text.
    recipe_or_factory : PlotRecipe or type or callable
        :class:`~plotato.recipes.PlotRecipe` instance, subclass, or factory returning one.
    overwrite : bool, default False
        Replace an existing registration when ``True``.

    Examples
    --------
    >>> import plotato as plt
    >>> plt.register_recipe("unit_box", lambda: plt.DisplayList().rect(0.2, 0.2, 1.5, 1.5, facecolor="#2563eb"), overwrite=True)
    >>> assert "unit_box" in plt.list_plugins()["recipes"]
    >>> _ = plt.unregister_recipe("unit_box")
    """
    from .recipes import PlotRecipe as _PlotRecipe

    key = _norm_key(name, "recipe")
    is_valid = (
        isinstance(recipe_or_factory, type)
        or isinstance(recipe_or_factory, _PlotRecipe)
        or callable(recipe_or_factory)
    )
    if not is_valid:
        raise TypeError("register_recipe expects a PlotRecipe or callable factory")
    with _LOCK:
        if key in _RECIPE_REGISTRY and not overwrite:
            raise ValueError(
                f"Recipe {name!r} is already registered; pass overwrite=True"
            )
        _RECIPE_REGISTRY[key] = _RecipeEntry(recipe_or_factory, str(description))
        _track_registration("recipes", key)


def unregister_recipe(name: str) -> bool:
    """Remove a registered plot recipe by ``name``.

    Parameters
    ----------
    name : str
        Registered recipe identifier.

    Returns
    -------
    bool
        ``True`` if removed, ``False`` otherwise.

    Examples
    --------
    >>> import plotato as plt
    >>> plt.register_recipe("temp_recipe", lambda: plt.DisplayList(), overwrite=True)
    >>> removed = plt.unregister_recipe("temp_recipe")
    >>> assert removed is True
    """
    key = _norm_key(name, "recipe")
    with _LOCK:
        return _RECIPE_REGISTRY.pop(key, None) is not None


def register_scale(
    name: str,
    scale_cls_or_factory: type[BaseScale] | Callable[..., BaseScale],
    *,
    overwrite: bool = False,
) -> None:
    """Register a custom axis scale class or factory for ``plt.Scale(name)`` and ``ax.format``.

    Parameters
    ----------
    name : str
        Case-insensitive scale identifier.
    scale_cls_or_factory : type[BaseScale] or callable
        :class:`~plotato.scales.BaseScale` subclass or callable returning one.
    overwrite : bool, default False
        Replace an existing scale when ``True``.

    Examples
    --------
    >>> import plotato as plt
    >>> class SqrtScale(plt.BaseScale):
    ...     name = "sqrt_demo"
    ...     def to_plotato_spec(self):
    ...         return plt.PowerScale(0.5).to_plotato_spec()
    >>> plt.register_scale("sqrt_demo", SqrtScale, overwrite=True)
    >>> assert "sqrt_demo" in plt.list_scales()
    >>> _ = plt.unregister_scale("sqrt_demo")
    """
    from .scales import _SCALE_REGISTRY, SCALES_PRESETS
    from .scales import BaseScale as _BaseScale

    key = _norm_key(name, "scale")
    if isinstance(scale_cls_or_factory, type):
        if not issubclass(scale_cls_or_factory, _BaseScale):
            raise TypeError("register_scale class must subclass plotato.BaseScale")
    elif not callable(scale_cls_or_factory):
        raise TypeError("register_scale expects a BaseScale subclass or callable")
    with _LOCK:
        is_existing = (
            key in _SCALE_REGISTRY
            or key in SCALES_PRESETS
            or key in _RUST_SCALE_ALIASES
        )
        if is_existing and not overwrite:
            raise ValueError(
                f"Scale {name!r} is already registered; pass overwrite=True"
            )
        _SCALE_REGISTRY[key] = scale_cls_or_factory  # type: ignore[assignment]
        _CUSTOM_SCALE_NAMES.add(key)
        _track_registration("scales", key)


def unregister_scale(name: str) -> bool:
    """Remove a previously registered custom scale by ``name``.

    Parameters
    ----------
    name : str
        Custom scale identifier.

    Returns
    -------
    bool
        ``True`` if removed, ``False`` otherwise.

    Examples
    --------
    >>> import plotato as plt
    >>> plt.register_scale("tmp_scale", lambda: plt.PowerScale(0.5), overwrite=True)
    >>> removed = plt.unregister_scale("tmp_scale")
    >>> assert removed is True
    """
    from .scales import _SCALE_REGISTRY

    key = _norm_key(name, "scale")
    with _LOCK:
        if key not in _CUSTOM_SCALE_NAMES:
            return False
        _CUSTOM_SCALE_NAMES.discard(key)
        return _SCALE_REGISTRY.pop(key, None) is not None


def list_scales() -> list[str]:
    """Return sorted names of all built-in and custom registered scales.

    Returns
    -------
    list of str
        Sorted scale identifiers recognized by :func:`plotato.Scale`.

    Examples
    --------
    >>> import plotato as plt
    >>> names = plt.list_scales()
    >>> has_core = "linear" in names and "log" in names
    >>> assert has_core
    """
    from .scales import _SCALE_REGISTRY, SCALES_PRESETS

    with _LOCK:
        return sorted(set(_SCALE_REGISTRY.keys()) | set(SCALES_PRESETS.keys()))


def register_projection(
    name: str,
    handler: Callable[..., object],
    *,
    aspect: float | str | None = None,
    overwrite: bool = False,
) -> None:
    """Register a custom projection setup hook resolved by ``subplots(proj=name)``.

    Parameters
    ----------
    name : str
        Case-insensitive projection identifier.
    handler : callable
        Setup callback ``handler(ax, **proj_kw)``.
    aspect : float or str, optional
        Optional default axes aspect ratio applied before calling ``handler``.
    overwrite : bool, default False
        Replace an existing custom projection when ``True``.

    Examples
    --------
    >>> import plotato as plt
    >>> plt.register_projection("unit_proj", lambda ax, **kw: ax.format(xlim=(-1, 1), ylim=(-1, 1)), aspect=1.0, overwrite=True)
    >>> assert "unit_proj" in plt.list_projections()
    >>> _ = plt.unregister_projection("unit_proj")
    """
    from ._figure_grid_proj import _GEO_PROJECTION_ALIASES
    from ._plotato import available_geo_projections

    key = _norm_key(name, "projection")
    if not callable(handler):
        raise TypeError("register_projection handler must be callable")
    builtin_projections = (
        {"2d", "3d", "polar", "taylor", "ternary", "wcs", "astro"}
        | set(_GEO_PROJECTION_ALIASES.keys())
        | {str(p).lower() for p in available_geo_projections()}
    )
    with _LOCK:
        if (
            key in _PROJECTION_REGISTRY or key in builtin_projections
        ) and not overwrite:
            raise ValueError(
                f"Projection {name!r} is already registered; pass overwrite=True"
            )
        _PROJECTION_REGISTRY[key] = _ProjectionEntry(handler, aspect)
        _track_registration("projections", key)


def unregister_projection(name: str) -> bool:
    """Remove a registered custom projection by ``name``.

    Parameters
    ----------
    name : str
        Custom projection identifier.

    Returns
    -------
    bool
        ``True`` if removed, ``False`` otherwise.

    Examples
    --------
    >>> import plotato as plt
    >>> plt.register_projection("tmp_proj", lambda ax, **kw: None, overwrite=True)
    >>> removed = plt.unregister_projection("tmp_proj")
    >>> assert removed is True
    """
    key = _norm_key(name, "projection")
    with _LOCK:
        return _PROJECTION_REGISTRY.pop(key, None) is not None


def list_projections() -> list[str]:
    """Return sorted names of built-in and custom registered projections.

    Returns
    -------
    list of str
        Sorted projection names accepted by ``plt.subplots(proj=...)``.

    Examples
    --------
    >>> import plotato as plt
    >>> projs = plt.list_projections()
    >>> has_core = "2d" in projs and "polar" in projs
    >>> assert has_core
    """
    from ._plotato import available_geo_projections

    built_ins = {"2d", "3d", "polar", "taylor", "ternary", "wcs", "astro"}
    with _LOCK:
        return sorted(
            built_ins
            | {str(p) for p in available_geo_projections()}
            | set(_PROJECTION_REGISTRY.keys())
        )


def register_colormap(
    name: str, cmap: ColormapLike, *, overwrite: bool = False
) -> None:
    """Register a single custom colormap under ``name``.

    Parameters
    ----------
    name : str
        Colormap identifier accepted by ``cmap=name``.
    cmap : ColormapLike
        :class:`~plotato.colors.Colormap`, sequence of colors, or ``(N, 4)`` RGBA LUT.
    overwrite : bool, default False
        Replace an existing custom colormap when ``True``.

    Examples
    --------
    >>> import plotato as plt
    >>> plt.register_colormap("aurora_demo", ["#0b132b", "#1c2541", "#5bc0be", "#f0f9e8"], overwrite=True)
    >>> cmap = plt.Colormap("aurora_demo")
    >>> assert cmap.base_name == "aurora_demo"
    >>> _ = plt.unregister_colormap("aurora_demo")
    """
    from ._colors_cmap_helpers import _is_builtin_cmap
    from .colors import _CUSTOM_CMAPS, register_cmaps

    if not isinstance(name, str) or not name.strip():
        raise ValueError("colormap name must be a non-empty string")
    clean = name.strip()
    low = clean.lower()
    with _LOCK:
        existing = [k for k in _CUSTOM_CMAPS if k.lower() == low]
        if (existing or _is_builtin_cmap(clean)) and not overwrite:
            raise ValueError(
                f"Colormap {name!r} is already registered; pass overwrite=True"
            )
        for old_key in existing:
            if old_key != clean:
                _CUSTOM_CMAPS.pop(old_key, None)
        register_cmaps({clean: cmap})
        _CUSTOM_COLORMAP_NAMES.add(clean)
        _track_registration("colormaps", clean)


def unregister_colormap(name: str) -> bool:
    """Remove a previously registered custom colormap by ``name``.

    Parameters
    ----------
    name : str
        Custom colormap identifier (matched case-insensitively).

    Returns
    -------
    bool
        ``True`` if a custom colormap was removed, ``False`` otherwise.

    Examples
    --------
    >>> import plotato as plt
    >>> plt.register_colormap("tmp_aurora", ["#0b132b", "#5bc0be", "#f0f9e8"], overwrite=True)
    >>> removed = plt.unregister_colormap("tmp_aurora")
    >>> assert removed is True
    """
    from .colors import _CUSTOM_CMAPS

    if not isinstance(name, str) or not name.strip():
        raise ValueError("colormap name must be a non-empty string")
    low = name.strip().lower()
    with _LOCK:
        matches = [k for k in list(_CUSTOM_CMAPS) if k.lower() == low]
        tracked = [k for k in list(_CUSTOM_COLORMAP_NAMES) if k.lower() == low]
        if not matches and not tracked:
            return False
        for key in matches:
            _CUSTOM_CMAPS.pop(key, None)
        for key in tracked:
            _CUSTOM_COLORMAP_NAMES.discard(key)
        return True


def register_control(
    plugin_kind: str,
    *,
    js_factory: str | None = None,
    py_evaluator: Callable[..., object] | None = None,
    overwrite: bool = False,
) -> None:
    """Register a custom interactive control plugin for ``fig.add_custom_control``.

    Parameters
    ----------
    plugin_kind : str
        Control plugin identifier matching ``window.__plotatoRegisterControl``.
    js_factory : str, optional
        JavaScript factory ``function(container, ctrl, api) { ... }`` injected into HTML exports.
    py_evaluator : callable, optional
        Optional Python host-side control evaluator invoked on control updates.
    overwrite : bool, default False
        Replace an existing control plugin when ``True``.

    Examples
    --------
    >>> import plotato as plt
    >>> plt.register_control("demo_knob", js_factory="function(el, c, api) { el.textContent = c.label; }", overwrite=True)
    >>> assert "demo_knob" in plt.list_plugins()["controls"]
    >>> _ = plt.unregister_control("demo_knob")
    """
    if not isinstance(plugin_kind, str) or not plugin_kind.strip():
        raise ValueError("plugin_kind must be a non-empty string")
    clean = plugin_kind.strip()
    if js_factory is not None and not isinstance(js_factory, str):
        raise TypeError("js_factory must be a JavaScript function expression string")
    if py_evaluator is not None and not callable(py_evaluator):
        raise TypeError("py_evaluator must be callable")
    with _LOCK:
        if clean in _CONTROL_REGISTRY and not overwrite:
            raise ValueError(
                f"Control plugin {plugin_kind!r} is already registered; pass overwrite=True"
            )
        _CONTROL_REGISTRY[clean] = _ControlPluginEntry(js_factory, py_evaluator)
        _track_registration("controls", clean)


def unregister_control(plugin_kind: str) -> bool:
    """Remove a registered custom control plugin by ``plugin_kind``.

    Parameters
    ----------
    plugin_kind : str
        Control plugin identifier.

    Returns
    -------
    bool
        ``True`` if removed, ``False`` otherwise.

    Examples
    --------
    >>> import plotato as plt
    >>> plt.register_control("tmp_ctrl", js_factory="function(el, c, api) {}", overwrite=True)
    >>> removed = plt.unregister_control("tmp_ctrl")
    >>> assert removed is True
    """
    if not isinstance(plugin_kind, str) or not plugin_kind.strip():
        raise ValueError("plugin_kind must be a non-empty string")
    with _LOCK:
        return _CONTROL_REGISTRY.pop(plugin_kind.strip(), None) is not None


def load_plugins(
    *, group: str = "plotato.plugins", force: bool = False
) -> dict[str, PluginLoadResult]:
    """Lazily discover and load Plotato plugins from ``importlib.metadata`` entry points.

    Parameters
    ----------
    group : str, default 'plotato.plugins'
        Entry point group name.
    force : bool, default False
        Unregister previously tracked entries for ``group`` and re-invoke entry points.

    Returns
    -------
    dict of str to PluginLoadResult
        Mapping from entry point name to its load outcome.

    Examples
    --------
    >>> import plotato as plt
    >>> loaded = plt.load_plugins(group="plotato.plugins.empty_test")
    >>> count = len(loaded)
    >>> assert isinstance(loaded, dict) and count == 0
    """
    with _LOCK:
        if not force and group in _LOADED_GROUPS:
            return dict(_LOADED_GROUPS[group])
        if force:
            _unregister_group_registrations(group)

        api = PluginAPI()
        results: dict[str, PluginLoadResult] = {}
        prev_group = getattr(_ACTIVE_LOAD_GROUP, "name", None)
        _ACTIVE_LOAD_GROUP.name = group
        try:
            for ep in importlib.metadata.entry_points(group=group):
                ep_name = str(ep.name)
                ep_val = str(getattr(ep, "value", ""))
                try:
                    obj = ep.load()
                    if callable(obj):
                        obj(api)
                    elif hasattr(obj, "register_plotato_plugin") and callable(
                        obj.register_plotato_plugin
                    ):
                        obj.register_plotato_plugin(api)
                    else:
                        raise TypeError(
                            f"Entry point {ep_name!r} is neither callable nor defines register_plotato_plugin(api)"
                        )
                    results[ep_name] = PluginLoadResult(ep_name, group, ep_val, True)
                except Exception as exc:  # plotato-broad-except: plugin load
                    results[ep_name] = PluginLoadResult(
                        ep_name, group, ep_val, False, f"{type(exc).__name__}: {exc}"
                    )
            _LOADED_GROUPS[group] = dict(results)
        finally:
            _ACTIVE_LOAD_GROUP.name = prev_group
        return dict(results)


def list_plugins() -> dict[str, list[str]]:
    """Return a summary dictionary of all registered Plotato extensions by category.

    Returns
    -------
    dict of str to list of str
        Keys ``"recipes"``, ``"scales"``, ``"projections"``, ``"colormaps"``,
        ``"backends"``, ``"controls"``, and ``"entry_points"``.

    Examples
    --------
    >>> import plotato as plt
    >>> summary = plt.list_plugins()
    >>> keys = set(summary.keys())
    >>> assert "recipes" in keys and "controls" in keys
    """
    from .backends import list_backends
    from .colors import _CUSTOM_CMAPS

    with _LOCK:
        eps = sorted({name for grp in _LOADED_GROUPS.values() for name in grp})
        return {
            "recipes": sorted(_RECIPE_REGISTRY),
            "scales": sorted(_CUSTOM_SCALE_NAMES),
            "projections": sorted(_PROJECTION_REGISTRY),
            "colormaps": sorted(_CUSTOM_CMAPS),
            "backends": sorted(list_backends()),
            "controls": sorted(_CONTROL_REGISTRY),
            "entry_points": eps,
        }


__all__ = [
    "PluginAPI",
    "PluginLoadResult",
    "evaluate_custom_control",
    "list_plugins",
    "list_projections",
    "list_scales",
    "load_plugins",
    "register_colormap",
    "register_control",
    "register_projection",
    "register_recipe",
    "register_scale",
    "unregister_colormap",
    "unregister_control",
    "unregister_projection",
    "unregister_recipe",
    "unregister_scale",
]
