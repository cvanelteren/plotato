"""Pluggable rendering backend registry and dispatcher for Plotato."""

from __future__ import annotations

import io
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ._typing import BackendName
    from ._typing_protocols import _FigureMixinHost
    from .figure import Figure

from .rc import rc
from .rosti import rosti_error as _rosti_error


@dataclass(frozen=True)
class BackendSpec:
    """Metadata and renderer entrypoint for a registered Plotato backend.

    Parameters
    ----------
    name : str
        Canonical lowercase backend identifier (for example ``"cpu"`` or ``"svg"``).
    renderer : Callable[..., object]
        Callable accepting ``(fig, **kwargs)`` and returning rendered output
        (bytes, markup string, or interactive handle).
    mime_type : str, default: "application/octet-stream"
        MIME type describing the rendered artifact (for example ``"image/svg+xml"``).
    file_ext : str, optional
        Default filename extension including leading dot (for example ``".svg"``),
        or ``None`` for interactive display backends.
    interactive : bool, default: False
        Whether the backend opens an interactive window or HTML/WASM viewer.
    description : str, default: ""
        Short human-readable summary of the backend's rendering engine.
    """

    name: str
    renderer: Callable[..., object]
    mime_type: str = "application/octet-stream"
    file_ext: str | None = None
    interactive: bool = False
    description: str = ""


# Rendering mode names that dispatch through the registered "wgpu" backend
# while preserving fine-grained quality/auto selection in `get_backend()`.
_BACKEND_MODES: frozenset[str] = frozenset({"auto", "wgpu-fast", "wgpu-quality"})

_BACKEND_ALIASES: dict[str, str] = {
    "wgpu_quality": "wgpu-quality",
    "quality": "wgpu-quality",
    "gpu": "wgpu",
    "wgpu_fast": "wgpu-fast",
    "fast": "wgpu-fast",
    "gpu-fast": "wgpu-fast",
    "gpu_fast": "wgpu-fast",
    "cpu-raster": "cpu",
    "cpu_raster": "cpu",
    "tiny-skia": "cpu",
    "tiny_skia": "cpu",
    "skia": "cpu",
    "resvg": "cpu",
    "typ": "typst",
    "latex": "typst",
    "htm": "html",
    "wasm": "html",
    "window": "gpui",
    "desktop": "gpui",
    "native": "gpui",
    "mpl": "matplotlib",
}


def _render_wgpu(fig: Figure | _FigureMixinHost, **kwargs: Any) -> bytes:
    """Render a figure to PNG bytes using the hardware GPU ``wgpu`` rasterizer."""
    kw = dict(kwargs)
    fast = kw.pop("fast", None)
    if fast is not None and "backend" not in kw:
        kw["backend"] = "wgpu-fast" if fast else "wgpu-quality"
    return fig.to_png(**kw)


def _render_cpu(fig: Figure | _FigureMixinHost, **kwargs: Any) -> bytes:
    """Render a figure to PNG bytes using the pure-Rust CPU rasterizer."""
    kw = dict(kwargs)
    kw["backend"] = "cpu"
    return fig.to_png(**kw)


def _render_svg(fig: Figure | _FigureMixinHost, **kwargs: Any) -> str:
    """Render a figure to a native vector SVG string."""
    return fig.to_svg(**kwargs)


def _render_pdf(fig: Figure | _FigureMixinHost, **kwargs: Any) -> bytes:
    """Render a figure to native vector PDF bytes."""
    return fig.to_pdf(**kwargs)


def _render_typst(fig: Figure | _FigureMixinHost, **kwargs: Any) -> str:
    """Render a figure to native Typst markup."""
    return fig.to_typst(**kwargs)


def _render_html(fig: Figure | _FigureMixinHost, **kwargs: object) -> str:
    """Render a figure to standalone interactive HTML/WASM."""
    return fig.to_html(**kwargs)


def _render_gpui(fig: Figure | _FigureMixinHost, **kwargs: Any) -> object:
    """Display a figure in an interactive native Zed GPUI 0.3 window."""
    kw = dict(kwargs)
    kw.setdefault("window", True)
    return fig.show(**kw)


def _render_matplotlib(fig: Figure | _FigureMixinHost, **kwargs: Any) -> object:
    """Render a figure through the Matplotlib Agg/vector escape-hatch bridge."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure as MplFigure
    except ImportError as exc:
        raise ImportError(
            "The 'matplotlib' backend requires `matplotlib` to be installed."
        ) from exc

    kw = dict(kwargs)
    fmt = str(kw.pop("format", "png")).strip().lower().lstrip(".")
    dpi = kw.pop("dpi", None)
    return_figure = bool(kw.pop("return_figure", False))

    if isinstance(fig, MplFigure) or (
        hasattr(fig, "savefig") and not hasattr(fig, "to_rgba")
    ):
        mpl_fig: Any = fig
        if mpl_fig.canvas is None:
            FigureCanvasAgg(mpl_fig)
        if return_figure:
            return mpl_fig
        save_kw = dict(kw)
        if dpi is not None:
            save_kw["dpi"] = float(dpi)
        if fmt == "svg":
            text_buf = io.StringIO()
            mpl_fig.savefig(text_buf, format="svg", **save_kw)
            return text_buf.getvalue()
        byte_buf = io.BytesIO()
        mpl_fig.savefig(byte_buf, format=fmt, **save_kw)
        return byte_buf.getvalue()

    eff_dpi = float(dpi) if dpi is not None else float(rc.get("dpi", 150.0))
    rgba = fig.to_rgba(dpi=eff_dpi)
    h_px, w_px = int(rgba.shape[0]), int(rgba.shape[1])
    w_in = max(0.1, w_px / eff_dpi)
    h_in = max(0.1, h_px / eff_dpi)

    mpl_fig = MplFigure(figsize=(w_in, h_in), dpi=eff_dpi)
    FigureCanvasAgg(mpl_fig)
    ax = mpl_fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.imshow(rgba)
    ax.set_axis_off()

    if return_figure:
        return mpl_fig

    if fmt == "svg":
        text_buf = io.StringIO()
        mpl_fig.savefig(text_buf, format="svg", dpi=eff_dpi, **kw)
        return text_buf.getvalue()

    byte_buf = io.BytesIO()
    mpl_fig.savefig(byte_buf, format=fmt, dpi=eff_dpi, **kw)
    return byte_buf.getvalue()


_REGISTRY: dict[str, BackendSpec] = {}
_ACTIVE_BACKEND: str = "wgpu"


def _normalize_key(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"Backend name must be a str, got {type(name).__name__}")
    key = name.strip().lower()
    if not key:
        raise ValueError("Backend name must not be empty")
    return key


def _try_resolve_backend_name(key: str) -> str | None:
    if key in _REGISTRY or key in _BACKEND_MODES:
        return key
    aliased = _BACKEND_ALIASES.get(key)
    if aliased is not None and (aliased in _REGISTRY or aliased in _BACKEND_MODES):
        return aliased
    return None


def _resolve_backend_name(name: str) -> str:
    key = _normalize_key(name)
    resolved = _try_resolve_backend_name(key)
    if resolved is not None:
        return resolved
    candidates = [*list_backends(), *sorted(_BACKEND_MODES)]
    raise ValueError(
        _rosti_error(
            "backend",
            f"Unknown backend {name!r}; expected one of {candidates}",
            value=name,
            candidates=candidates,
        )
    )


_normalize_backend = _resolve_backend_name


def _resolve_spec_key(canonical: str) -> str:
    if canonical in _BACKEND_MODES and "wgpu" in _REGISTRY:
        return "wgpu"
    return canonical


def register_backend(
    name: str,
    renderer: Callable[..., object],
    *,
    mime_type: str = "application/octet-stream",
    file_ext: str | None = None,
    interactive: bool = False,
    description: str = "",
) -> BackendSpec:
    """Register (or replace) a rendering backend in the global registry.

    Parameters
    ----------
    name : str
        Backend name (normalized to stripped lowercase).
    renderer : Callable[..., object]
        Callable accepting ``(fig, **kwargs)`` that produces the rendered output.
    mime_type : str, default: "application/octet-stream"
        MIME media type for the rendered payload.
    file_ext : str, optional
        Default file extension such as ``".png"`` or ``".svg"``; ``None`` for
        non-file interactive targets.
    interactive : bool, default: False
        Set to ``True`` for interactive display or browser backends.
    description : str, default: ""
        Short human-readable description of the backend.

    Returns
    -------
    BackendSpec
        Registered immutable backend specification stored in the registry.

    Raises
    ------
    TypeError
        If ``name`` is not a ``str`` or ``renderer`` is not callable.
    ValueError
        If ``name`` is empty after stripping whitespace.
    """
    key = _normalize_key(name)
    if not callable(renderer):
        raise TypeError(
            f"Backend renderer must be callable, got {type(renderer).__name__}"
        )
    spec = BackendSpec(
        name=key,
        renderer=renderer,
        mime_type=str(mime_type),
        file_ext=file_ext,
        interactive=bool(interactive),
        description=str(description),
    )
    _REGISTRY[key] = spec
    return spec


def unregister_backend(name: str) -> None:
    """Remove a backend from the global registry.

    If the removed backend is currently active, the active backend automatically
    falls back to ``"wgpu"`` (or the next remaining registered backend).

    Parameters
    ----------
    name : str
        Canonical name of the registered backend to remove.

    Raises
    ------
    ValueError
        If ``name`` is empty or not currently registered.
    """
    global _ACTIVE_BACKEND
    key = _normalize_key(name)
    if key not in _REGISTRY:
        raise ValueError(
            f"Unknown backend {name!r}; registered backends: {list_backends()}"
        )
    del _REGISTRY[key]
    rc_backend = rc.get("backend")
    rc_matches = False
    if isinstance(rc_backend, str) and rc_backend.strip():
        rc_key = _normalize_key(rc_backend)
        rc_canonical = _BACKEND_ALIASES.get(rc_key, rc_key)
        rc_matches = rc_key == key or rc_canonical == key
    if _ACTIVE_BACKEND == key or rc_matches:
        fallback = "wgpu" if "wgpu" in _REGISTRY else next(iter(_REGISTRY), None)
        if fallback is not None:
            set_backend(fallback)
        else:
            _ACTIVE_BACKEND = "wgpu"
            rc["backend"] = "wgpu"


def list_backends() -> list[str]:
    """Return the canonical names of all registered rendering backends.

    Returns
    -------
    list[str]
        List of registered backend identifiers (for example ``"wgpu"``,
        ``"cpu"``, ``"svg"``, ``"pdf"``, ``"typst"``, ``"html"``).
    """
    return list(_REGISTRY.keys())


def get_backend() -> str:
    """Return the currently active rendering backend name.

    Checks ``rc['backend']`` first (resolving aliases such as ``"gpu"`` or
    ``"tiny-skia"``) and falls back to the module-level active backend.

    Returns
    -------
    str
        Canonical lowercase name of the active rendering backend.
    """
    rc_backend = rc.get("backend")
    if isinstance(rc_backend, str):
        resolved = _try_resolve_backend_name(rc_backend.strip().lower())
        if resolved is not None:
            return resolved
    return _ACTIVE_BACKEND


def set_backend(name: BackendName | str) -> str:
    """Switch the active rendering backend and synchronize ``rc['backend']``.

    Parameters
    ----------
    name : BackendName or str
        Canonical backend name or alias (for example ``"auto"``, ``"wgpu"``,
        ``"wgpu-fast"``, ``"wgpu-quality"``, ``"cpu"``, ``"svg"``, ``"pdf"``,
        ``"html"``, ``"typst"``, ``"gpui"``, or ``"tiny-skia"``).

    Returns
    -------
    str
        Canonical resolved backend name now active.

    Raises
    ------
    ValueError
        If ``name`` does not match any registered backend or alias.
    """
    global _ACTIVE_BACKEND
    canonical = _resolve_backend_name(name)
    _ACTIVE_BACKEND = canonical
    rc["backend"] = canonical
    return canonical


switch_backend = set_backend


def get_backend_spec(name: str | None = None) -> BackendSpec:
    """Return the ``BackendSpec`` for ``name`` (or the active backend if ``None``).

    Parameters
    ----------
    name : str, optional
        Backend name or alias to inspect. When ``None``, returns the spec for
        the currently active backend.

    Returns
    -------
    BackendSpec
        Immutable metadata and renderer entrypoint for the resolved backend.

    Raises
    ------
    ValueError
        If ``name`` does not match any registered backend or alias.
    """
    target = get_backend() if name is None else _resolve_backend_name(name)
    return _REGISTRY[_resolve_spec_key(target)]


@contextmanager
def backend_context(name: str) -> Iterator[str]:
    """Temporarily switch the active rendering backend inside a ``with`` block.

    Restores both the previous active backend and ``rc['backend']`` explicitness
    on context exit, even when an exception is raised.

    Parameters
    ----------
    name : str
        Canonical backend name or alias to activate for the duration of the
        context manager block.

    Yields
    ------
    str
        Canonical name of the activated backend.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 4.0 * np.pi, 100)
    >>> fig, ax = plt.subplots(refwidth=3.2)
    >>> ax.plot(x, np.cos(x) * np.exp(-0.15 * x))
    >>> with plt.backend_context("svg") as active:
    ...     out = plt.render_figure(fig)
    ...     assert active == "svg" and "<svg" in out
    """
    prev = get_backend()
    prev_explicit = rc.is_explicit("backend")
    canonical = set_backend(name)
    try:
        yield canonical
    finally:
        set_backend(prev)
        if not prev_explicit:
            rc._explicit.discard("backend")


def render_figure(fig: Figure, backend: str | None = None, **kwargs: object) -> Any:
    """Dispatch rendering of ``fig`` to ``backend`` (or the active backend if ``None``).

    Parameters
    ----------
    fig : Figure
        Plotato ``Figure`` instance (or Matplotlib ``Figure`` when targeting the
        ``"matplotlib"`` backend) to render.
    backend : str, optional
        Target backend name or alias (for example ``"svg"``, ``"cpu"``,
        ``"pdf"``, ``"typst"``). Defaults to ``get_backend()`` when ``None``.
    **kwargs : Any
        Additional backend-specific rendering options forwarded to the backend's
        renderer callable (for example ``dpi=300`` for raster output).

    Returns
    -------
    Any
        Rendered payload returned by the selected backend (``bytes`` for PNG/PDF,
        ``str`` for SVG/Typst/HTML, or an interactive handle).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> freq = np.linspace(1.0, 50.0, 120)
    >>> gain = 1.0 / np.sqrt(1.0 + (freq / 12.0) ** 2)
    >>> fig, ax = plt.subplots(refwidth=3.2)
    >>> ax.plot(freq, gain)
    >>> ax.format(xlabel="Frequency ($f$, Hz)", ylabel="Gain ($|H|$)")
    >>> svg = plt.render_figure(fig, backend="svg")
    >>> assert "<svg" in svg
    """
    target = get_backend() if backend is None else _resolve_backend_name(backend)
    spec = _REGISTRY[_resolve_spec_key(target)]
    kw = dict(kwargs)
    if target == "wgpu-fast":
        kw.setdefault("fast", True)
    elif target == "wgpu-quality":
        kw.setdefault("fast", False)
    return spec.renderer(fig, **kw)


def _register_builtin_backends() -> None:
    register_backend(
        "wgpu",
        _render_wgpu,
        mime_type="image/png",
        file_ext=".png",
        interactive=False,
        description="Hardware GPU 2D/3D raster renderer via wgpu (PNG/RGBA)",
    )
    register_backend(
        "cpu",
        _render_cpu,
        mime_type="image/png",
        file_ext=".png",
        interactive=False,
        description="Pure-Rust CPU raster renderer via tiny-skia/resvg (PNG/RGBA)",
    )
    register_backend(
        "svg",
        _render_svg,
        mime_type="image/svg+xml",
        file_ext=".svg",
        interactive=False,
        description="Native vector SVG renderer",
    )
    register_backend(
        "pdf",
        _render_pdf,
        mime_type="application/pdf",
        file_ext=".pdf",
        interactive=False,
        description="Native vector PDF renderer",
    )
    register_backend(
        "typst",
        _render_typst,
        mime_type="text/typst",
        file_ext=".typ",
        interactive=False,
        description="Native Typst math and vector markup renderer",
    )
    register_backend(
        "html",
        _render_html,
        mime_type="text/html",
        file_ext=".html",
        interactive=True,
        description="Standalone interactive HTML/WASM viewer",
    )
    register_backend(
        "gpui",
        _render_gpui,
        mime_type="application/x-gpui-window",
        file_ext=None,
        interactive=True,
        description="Interactive Zed GPUI 0.3 native desktop window",
    )
    register_backend(
        "matplotlib",
        _render_matplotlib,
        mime_type="image/png",
        file_ext=".png",
        interactive=False,
        description="Matplotlib Agg/vector escape-hatch bridge",
    )


_register_builtin_backends()

__all__ = [
    "BackendSpec",
    "get_backend",
    "set_backend",
    "switch_backend",
    "list_backends",
    "get_backend_spec",
    "register_backend",
    "unregister_backend",
    "backend_context",
    "render_figure",
]
