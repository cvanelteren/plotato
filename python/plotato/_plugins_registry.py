"""Internal registry state, ``PluginAPI`` facade, and control helpers for ``plotato.plugins``."""

from __future__ import annotations

import functools
import inspect
import json
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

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
_GROUP_REGISTRATIONS: dict[str, dict[str, set[str]]] = {}
_ACTIVE_LOAD_GROUP = threading.local()
_RUST_SCALE_ALIASES = frozenset({"log2", "log10", "ln", "loge", "sqrt"})
_CLOSING_SCRIPT_RE = re.compile(r"</(script)", re.IGNORECASE)


def _norm_key(name: str, kind: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{kind} name must be a non-empty string")
    return name.strip().lower()


def _track_registration(category: str, key: str) -> None:
    group = getattr(_ACTIVE_LOAD_GROUP, "name", None)
    if isinstance(group, str) and group:
        _GROUP_REGISTRATIONS.setdefault(group, {}).setdefault(category, set()).add(key)


def _unregister_group_registrations(group: str) -> None:
    """Remove all registrations previously recorded while loading ``group``."""
    tracked = _GROUP_REGISTRATIONS.pop(group, None)
    if not tracked:
        return
    for key in tracked.get("recipes", ()):
        _RECIPE_REGISTRY.pop(key, None)
    if tracked.get("scales"):
        from .scales import _SCALE_REGISTRY

        for key in tracked["scales"]:
            _CUSTOM_SCALE_NAMES.discard(key)
            _SCALE_REGISTRY.pop(key, None)
    for key in tracked.get("projections", ()):
        _PROJECTION_REGISTRY.pop(key, None)
    if tracked.get("colormaps"):
        from .colors import _CUSTOM_CMAPS

        lows = {k.lower() for k in tracked["colormaps"]}
        for k in [k for k in list(_CUSTOM_CMAPS) if k.lower() in lows]:
            _CUSTOM_CMAPS.pop(k, None)
        for k in [k for k in list(_CUSTOM_COLORMAP_NAMES) if k.lower() in lows]:
            _CUSTOM_COLORMAP_NAMES.discard(k)
    for key in tracked.get("controls", ()):
        _CONTROL_REGISTRY.pop(key, None)
    if tracked.get("backends"):
        from .backends import list_backends, unregister_backend

        active = set(list_backends())
        for key in tracked["backends"]:
            if key in active:
                unregister_backend(key)
                active.discard(key)


def _format_plugin_load_errors() -> str:
    """Summarize failed plugin entry points for actionable lookup diagnostics."""
    with _LOCK:
        failed = [
            res
            for grp in _LOADED_GROUPS.values()
            for res in grp.values()
            if not res.loaded
        ]
    if not failed:
        return ""
    details = "; ".join(f"{r.name} ({r.error or 'unknown error'})" for r in failed[:5])
    extra = f" (+{len(failed) - 5} more)" if len(failed) > 5 else ""
    return f" Failed plugin entry points: {details}{extra}."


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
        name, recipe_or_factory, overwrite, description : object
            Arguments forwarded to :func:`plotato.plugins.register_recipe`.
        """
        from .plugins import register_recipe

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
        name, scale_cls_or_factory, overwrite : object
            Arguments forwarded to :func:`plotato.plugins.register_scale`.
        """
        from .plugins import register_scale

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
        name, handler, aspect, overwrite : object
            Arguments forwarded to :func:`plotato.plugins.register_projection`.
        """
        from .plugins import register_projection

        register_projection(name, handler, aspect=aspect, overwrite=overwrite)

    def register_colormap(
        self, name: str, cmap: ColormapLike, *, overwrite: bool = False
    ) -> None:
        """Register a custom colormap by name.

        Parameters
        ----------
        name, cmap, overwrite : object
            Arguments forwarded to :func:`plotato.plugins.register_colormap`.
        """
        from .plugins import register_colormap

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
        plugin_kind, js_factory, py_evaluator, overwrite : object
            Arguments forwarded to :func:`plotato.plugins.register_control`.
        """
        from .plugins import register_control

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
        overwrite: bool = False,
    ) -> None:
        """Register a custom rendering backend.

        Parameters
        ----------
        name, renderer, mime_type, file_ext, interactive, description, overwrite : object
            Backend metadata and renderer callable forwarded to
            :func:`plotato.backends.register_backend`.
        """
        from .backends import list_backends as _list_backends
        from .backends import register_backend as _reg_backend

        key = _norm_key(name, "backend")
        with _LOCK:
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
            _track_registration("backends", key)


def _ensure_default_plugins_loaded() -> None:
    if "plotato.plugins" not in _LOADED_GROUPS:
        from .plugins import load_plugins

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


def evaluate_custom_control(
    plugin_kind: str,
    value: object,
    config: Mapping[str, object] | None = None,
) -> object:
    """Evaluate a registered custom control's ``py_evaluator`` for ``value``.

    Parameters
    ----------
    plugin_kind : str
        Registered custom control identifier.
    value : object
        Raw control value emitted by a widget or host caller.
    config : mapping of str to object, optional
        Custom control configuration dictionary supplied to ``add_custom_control``.

    Returns
    -------
    object
        Result returned by ``py_evaluator``, or ``value`` unchanged when no
        ``py_evaluator`` is registered for ``plugin_kind``.

    Examples
    --------
    >>> import plotato as plt
    >>> plt.register_control(
    ...     "gain_eval_demo",
    ...     py_evaluator=lambda val, cfg: float(val) * float(cfg.get("scale", 1.0)),
    ...     overwrite=True,
    ... )
    >>> out = plt.plugins.evaluate_custom_control("gain_eval_demo", 2.5, {"scale": 4.0})
    >>> assert out == 10.0
    >>> _ = plt.unregister_control("gain_eval_demo")
    """
    entry = _resolve_custom_control(plugin_kind)
    if entry is None or entry.py_evaluator is None:
        return value
    evaluator = entry.py_evaluator
    cfg = dict(config) if config is not None else {}
    try:
        params = list(inspect.signature(evaluator).parameters.values())
    except (TypeError, ValueError):
        return evaluator(value, cfg)
    positional = [
        p
        for p in params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    if has_varargs or len(positional) >= 2:
        return evaluator(value, cfg)
    return evaluator(value)


def _prepare_custom_control_handler(
    plugin_kind: str,
    config: Mapping[str, object],
    on_change: Callable[..., object] | None,
) -> Callable[[object], object] | None:
    """Wrap ``on_change`` (or registered ``py_evaluator``) for custom control updates."""
    cfg = dict(config)
    if on_change is not None:

        def _evaluated_callback(raw_value: object) -> object:
            return on_change(evaluate_custom_control(plugin_kind, raw_value, cfg))

        return _evaluated_callback

    entry = _resolve_custom_control(plugin_kind)
    if entry is not None and entry.py_evaluator is not None:

        def _evaluator_only(raw_value: object) -> object:
            return evaluate_custom_control(plugin_kind, raw_value, cfg)

        return _evaluator_only
    return None


def _evaluate_figure_custom_control(
    fig: Figure | _FigureMixinHost, control_id: str, value: object
) -> object:
    """Resolve ``control_id`` from ``fig.interactive_spec()`` and run its ``py_evaluator``."""
    spec_fn = getattr(fig, "interactive_spec", None)
    spec = spec_fn() if callable(spec_fn) else None
    controls = spec.get("controls") if isinstance(spec, Mapping) else None
    if not isinstance(controls, list):
        raise ValueError(f"Unknown custom control {control_id!r}")
    for ctrl in controls:
        if (
            isinstance(ctrl, Mapping)
            and ctrl.get("kind") == "custom"
            and ctrl.get("id") == str(control_id)
        ):
            pkind = str(ctrl.get("plugin_kind", ""))
            raw_cfg = ctrl.get("config")
            cfg = raw_cfg if isinstance(raw_cfg, Mapping) else {}
            return evaluate_custom_control(pkind, value, cfg)
    raise ValueError(f"Unknown custom control {control_id!r}")


def _escape_inline_script(js_source: str) -> str:
    """Escape closing ``</script`` tags case-insensitively inside inline HTML scripts."""
    return _CLOSING_SCRIPT_RE.sub(r"<\\/\1", js_source)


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
        safe = _escape_inline_script(entry.js_factory)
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
    def _wrapped(
        self: Figure | _FigureMixinHost, *args: object, **kwargs: object
    ) -> str:
        return _inject_control_plugin_scripts(orig(self, *args, **kwargs), self)

    _wrapped._plotato_control_plugin_wrapped = True  # type: ignore[attr-defined]
    return _wrapped


def _wrap_figure_html_exports(cls: type[object]) -> None:
    for method_name in ("to_html", "to_embed_html"):
        orig = getattr(cls, method_name, None)
        if orig is None or getattr(orig, "_plotato_control_plugin_wrapped", False):
            continue
        setattr(cls, method_name, _make_html_wrapper(orig))
