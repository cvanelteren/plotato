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

import functools
import importlib.metadata
import json
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ._typing import ColormapLike

if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost
    from .figure import Figure
    from .recipes import DisplayList, PlotRecipe
    from .scales import BaseScale


@dataclass(frozen=True)
class PluginLoadResult:
    """Outcome record returned by :func:`load_plugins` for a single entry point.

    Parameters
    ----------
    name, group, value : str
        Entry point name, group (typically ``"plotato.plugins"``), and target string.
    loaded : bool
        ``True`` if the plugin loaded without error.
    error : str or None, optional
        Error summary when ``loaded`` is ``False``.

    Examples
    --------
    >>> import plotato as plt
    >>> res = plt.PluginLoadResult("demo", "plotato.plugins", "demo:register", True)
    >>> status = (res.loaded, res.error)
    >>> assert status == (True, None)
    """

    name: str
    group: str
    value: str
    loaded: bool
    error: str | None = None


@dataclass(frozen=True)
class _RecipeEntry:
    factory: object
    description: str = ""


@dataclass(frozen=True)
class _ProjectionEntry:
    handler: Callable[..., object]
    aspect: float | str | None = None


@dataclass(frozen=True)
class _ControlPluginEntry:
    js_factory: str | None = None
    py_evaluator: Callable[..., object] | None = None


_LOCK = threading.RLock()
_RECIPE_REGISTRY: dict[str, _RecipeEntry] = {}
_PROJECTION_REGISTRY: dict[str, _ProjectionEntry] = {}
_CONTROL_REGISTRY: dict[str, _ControlPluginEntry] = {}
_CUSTOM_SCALE_NAMES: set[str] = set()
_CUSTOM_COLORMAP_NAMES: set[str] = set()
_LOADED_GROUPS: dict[str, dict[str, PluginLoadResult]] = {}


def _norm_key(name: str, kind: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{kind} name must be a non-empty string")
    return name.strip().lower()


def register_recipe(
    name: str,
    recipe_or_factory: PlotRecipe | Callable[..., PlotRecipe | DisplayList],
    *,
    overwrite: bool = False,
    description: str = "",
) -> None:
    """Register a custom plot recipe or recipe factory under ``name``.

    Parameters
    ----------
    name, description : str
        Case-insensitive recipe identifier and optional description text.
    recipe_or_factory : PlotRecipe or callable
        :class:`~plotato.recipes.PlotRecipe` instance/subclass or factory returning one.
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
    if not (isinstance(recipe_or_factory, _PlotRecipe) or callable(recipe_or_factory)):
        raise TypeError("register_recipe expects a PlotRecipe or callable factory")
    with _LOCK:
        if key in _RECIPE_REGISTRY and not overwrite:
            raise ValueError(
                f"Recipe {name!r} is already registered; pass overwrite=True"
            )
        _RECIPE_REGISTRY[key] = _RecipeEntry(recipe_or_factory, str(description))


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
    from .scales import _SCALE_REGISTRY
    from .scales import BaseScale as _BaseScale

    key = _norm_key(name, "scale")
    if isinstance(scale_cls_or_factory, type):
        if not issubclass(scale_cls_or_factory, _BaseScale):
            raise TypeError("register_scale class must subclass plotato.BaseScale")
    elif not callable(scale_cls_or_factory):
        raise TypeError("register_scale expects a BaseScale subclass or callable")
    with _LOCK:
        if key in _SCALE_REGISTRY and not overwrite:
            raise ValueError(
                f"Scale {name!r} is already registered; pass overwrite=True"
            )
        _SCALE_REGISTRY[key] = scale_cls_or_factory  # type: ignore[assignment]
        _CUSTOM_SCALE_NAMES.add(key)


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
    key = _norm_key(name, "projection")
    if not callable(handler):
        raise TypeError("register_projection handler must be callable")
    with _LOCK:
        if key in _PROJECTION_REGISTRY and not overwrite:
            raise ValueError(
                f"Projection {name!r} is already registered; pass overwrite=True"
            )
        _PROJECTION_REGISTRY[key] = _ProjectionEntry(handler, aspect)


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
    """
    from .colors import _CUSTOM_CMAPS, register_cmaps

    if not isinstance(name, str) or not name.strip():
        raise ValueError("colormap name must be a non-empty string")
    clean = name.strip()
    low = clean.lower()
    with _LOCK:
        existing = [k for k in _CUSTOM_CMAPS if k.lower() == low]
        if existing and not overwrite:
            raise ValueError(
                f"Colormap {name!r} is already registered; pass overwrite=True"
            )
        for old_key in existing:
            if old_key != clean:
                _CUSTOM_CMAPS.pop(old_key, None)
        register_cmaps({clean: cmap})
        _CUSTOM_COLORMAP_NAMES.add(clean)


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
        Optional Python host-side control evaluator.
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


class PluginAPI:
    """Capability facade passed to third-party ``plotato.plugins`` entry points.

    Examples
    --------
    >>> import plotato as plt
    >>> api = plt.PluginAPI()
    >>> ready = hasattr(api, "register_recipe") and hasattr(api, "register_control")
    >>> assert ready
    """

    def register_recipe(
        self,
        name: str,
        recipe_or_factory: PlotRecipe | Callable[..., PlotRecipe | DisplayList],
        *,
        overwrite: bool = False,
        description: str = "",
    ) -> None:
        """Register a custom plot recipe.

        Parameters
        ----------
        name, recipe_or_factory, overwrite, description : Any
            Arguments forwarded to :func:`register_recipe`.
        """
        register_recipe(
            name, recipe_or_factory, overwrite=overwrite, description=description
        )

    def register_scale(
        self,
        name: str,
        scale_cls_or_factory: type[BaseScale] | Callable[..., BaseScale],
        *,
        overwrite: bool = False,
    ) -> None:
        """Register a custom axis scale class or factory.

        Parameters
        ----------
        name, scale_cls_or_factory, overwrite : Any
            Arguments forwarded to :func:`register_scale`.
        """
        register_scale(name, scale_cls_or_factory, overwrite=overwrite)

    def register_projection(
        self,
        name: str,
        handler: Callable[..., object],
        *,
        aspect: float | str | None = None,
        overwrite: bool = False,
    ) -> None:
        """Register a custom projection handler.

        Parameters
        ----------
        name, handler, aspect, overwrite : Any
            Arguments forwarded to :func:`register_projection`.
        """
        register_projection(name, handler, aspect=aspect, overwrite=overwrite)

    def register_colormap(
        self, name: str, cmap: ColormapLike, *, overwrite: bool = False
    ) -> None:
        """Register a custom colormap by name.

        Parameters
        ----------
        name, cmap, overwrite : Any
            Arguments forwarded to :func:`register_colormap`.
        """
        register_colormap(name, cmap, overwrite=overwrite)

    def register_control(
        self,
        plugin_kind: str,
        *,
        js_factory: str | None = None,
        py_evaluator: Callable[..., object] | None = None,
        overwrite: bool = False,
    ) -> None:
        """Register a custom interactive control widget plugin.

        Parameters
        ----------
        plugin_kind, js_factory, py_evaluator, overwrite : Any
            Arguments forwarded to :func:`register_control`.
        """
        register_control(
            plugin_kind,
            js_factory=js_factory,
            py_evaluator=py_evaluator,
            overwrite=overwrite,
        )

    def register_backend(
        self,
        name: str,
        renderer: Callable[..., object],
        *,
        mime_type: str = "application/octet-stream",
        file_ext: str | None = None,
        interactive: bool = False,
        description: str = "",
        overwrite: bool = True,
    ) -> None:
        """Register a custom rendering backend.

        Parameters
        ----------
        name, renderer, mime_type, file_ext, interactive, description, overwrite : Any
            Backend metadata and renderer callable forwarded to
            :func:`plotato.backends.register_backend`.
        """
        from .backends import list_backends as _list_backends
        from .backends import register_backend as _reg_backend

        key = _norm_key(name, "backend")
        if not overwrite and key in _list_backends():
            raise ValueError(
                f"Backend {name!r} is already registered; pass overwrite=True"
            )
        _reg_backend(
            name,
            renderer,
            mime_type=mime_type,
            file_ext=file_ext,
            interactive=interactive,
            description=description,
        )


def load_plugins(
    *, group: str = "plotato.plugins", force: bool = False
) -> dict[str, PluginLoadResult]:
    """Lazily discover and load Plotato plugins from ``importlib.metadata`` entry points.

    Parameters
    ----------
    group : str, default 'plotato.plugins'
        Entry point group name.
    force : bool, default False
        Re-scan and re-invoke entry points even if ``group`` was already loaded.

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

    api = PluginAPI()
    results: dict[str, PluginLoadResult] = {}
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
        except Exception as exc:  # noqa: BLE001 - isolate third-party plugin load errors
            results[ep_name] = PluginLoadResult(
                ep_name, group, ep_val, False, f"{type(exc).__name__}: {exc}"
            )

    with _LOCK:
        _LOADED_GROUPS[group] = dict(results)
    return results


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


def _ensure_default_plugins_loaded() -> None:
    if "plotato.plugins" not in _LOADED_GROUPS:
        load_plugins(group="plotato.plugins")


def _resolve_recipe(name: str) -> object | None:
    key = _norm_key(name, "recipe")
    with _LOCK:
        entry = _RECIPE_REGISTRY.get(key)
    if entry is None:
        _ensure_default_plugins_loaded()
        with _LOCK:
            entry = _RECIPE_REGISTRY.get(key)
    return entry.factory if entry is not None else None


def _resolve_custom_projection(
    name: str,
) -> tuple[Callable[..., object], float | str | None] | None:
    key = name.strip().lower()
    with _LOCK:
        entry = _PROJECTION_REGISTRY.get(key)
    if entry is None:
        _ensure_default_plugins_loaded()
        with _LOCK:
            entry = _PROJECTION_REGISTRY.get(key)
    return (entry.handler, entry.aspect) if entry is not None else None


def _resolve_custom_control(plugin_kind: str) -> _ControlPluginEntry | None:
    clean = plugin_kind.strip()
    with _LOCK:
        entry = _CONTROL_REGISTRY.get(clean)
    if entry is None:
        _ensure_default_plugins_loaded()
        with _LOCK:
            entry = _CONTROL_REGISTRY.get(clean)
    return entry


_RUST_SCALE_ALIASES = frozenset({"log2", "log10", "ln", "loge", "sqrt"})


def _resolve_custom_scale_spec(name: str) -> object | None:
    """Resolve a registered custom scale name to its Rust-compatible scale spec."""
    from .scales import _SCALE_REGISTRY, SCALES_PRESETS, Scale

    key = name.strip().lower()
    with _LOCK:
        is_custom = key in _CUSTOM_SCALE_NAMES
    builtins = _RUST_SCALE_ALIASES | _SCALE_REGISTRY.keys() | SCALES_PRESETS.keys()
    if not is_custom and key not in builtins:
        _ensure_default_plugins_loaded()
        with _LOCK:
            is_custom = key in _CUSTOM_SCALE_NAMES
    return Scale(key).to_plotato_spec() if is_custom else None


def _inject_control_plugin_scripts(html: str, fig: Figure | _FigureMixinHost) -> str:
    """Inject ``window.__plotatoRegisterControl`` scripts for custom controls on ``fig``."""
    spec_fn = getattr(fig, "interactive_spec", None)
    spec = spec_fn() if callable(spec_fn) else None
    controls = spec.get("controls") if isinstance(spec, Mapping) else None
    if not isinstance(controls, list) or not controls:
        return html
    snippets, seen = [], set()
    for ctrl in controls:
        if not isinstance(ctrl, Mapping) or ctrl.get("kind") != "custom":
            continue
        pkind = ctrl.get("plugin_kind")
        if not isinstance(pkind, str) or not pkind or pkind in seen:
            continue
        seen.add(pkind)
        entry = _resolve_custom_control(pkind)
        if entry is None or not entry.js_factory:
            continue
        safe = entry.js_factory.replace("</script", "<\\/script")
        snippets.append(
            f"window.__plotatoRegisterControl({json.dumps(pkind)}, ({safe}));"
        )
    if not snippets:
        return html
    block = (
        "<script>(function(){window.__plotatoControlPlugins=window.__plotatoControlPlugins||{};"
        'window.__plotatoRegisterControl=window.__plotatoRegisterControl||function(k,f){if(typeof k==="string"&&k&&typeof f==="function"){window.__plotatoControlPlugins[k]=f;}};'
        + "".join(snippets)
        + "})();</script>"
    )
    if (idx := html.find("<script")) != -1:
        return html[:idx] + block + html[idx:]
    if (bidx := html.rfind("</body>")) != -1:
        return html[:bidx] + block + html[bidx:]
    return html + block


def _make_html_wrapper(orig: Callable[..., str]) -> Callable[..., str]:
    @functools.wraps(orig)
    def _wrapped(self: Any, *args: Any, **kwargs: Any) -> str:
        return _inject_control_plugin_scripts(orig(self, *args, **kwargs), self)

    _wrapped._plotato_control_plugin_wrapped = True  # type: ignore[attr-defined]
    return _wrapped


def _wrap_figure_html_exports(cls: type[Any]) -> None:
    for method_name in ("to_html", "to_embed_html"):
        orig = getattr(cls, method_name, None)
        if orig is None or getattr(orig, "_plotato_control_plugin_wrapped", False):
            continue
        setattr(cls, method_name, _make_html_wrapper(orig))


__all__ = [
    "PluginAPI",
    "PluginLoadResult",
    "list_plugins",
    "list_projections",
    "list_scales",
    "load_plugins",
    "register_colormap",
    "register_control",
    "register_projection",
    "register_recipe",
    "register_scale",
    "unregister_control",
    "unregister_projection",
    "unregister_recipe",
    "unregister_scale",
]
