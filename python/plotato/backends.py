"""Pluggable rendering backend registry and dispatcher for Plotato."""

from __future__ import annotations

import io
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from .rc import rc
from .rosti import rosti_error as _rosti_error


@dataclass(frozen=True)
class BackendSpec:
    """Metadata and renderer entrypoint for a registered Plotato backend."""

    name: str
    renderer: Callable[..., Any]
    mime_type: str = "application/octet-stream"
    file_ext: str | None = None
    interactive: bool = False
    description: str = ""


_BACKEND_ALIASES: dict[str, str] = {
    "wgpu-quality": "wgpu",
    "wgpu_quality": "wgpu",
    "quality": "wgpu",
    "gpu": "wgpu",
    "wgpu-fast": "wgpu",
    "wgpu_fast": "wgpu",
    "fast": "wgpu",
    "cpu-raster": "cpu",
    "cpu_raster": "cpu",
    "tiny-skia": "cpu",
    "tiny_skia": "cpu",
    "skia": "cpu",
    "resvg": "cpu",
    "typ": "typst",
    "latex": "typst",
    "htm": "html",
    "window": "gpui",
    "desktop": "gpui",
    "native": "gpui",
    "mpl": "matplotlib",
}


def _render_wgpu(fig: Any, **kwargs: Any) -> bytes:
    """Render a figure to PNG bytes using the hardware GPU ``wgpu`` rasterizer."""
    return fig.to_png(**kwargs)


def _render_cpu(fig: Any, **kwargs: Any) -> bytes:
    """Render a figure to PNG bytes using the pure-Rust CPU rasterizer."""
    kw = dict(kwargs)
    kw["backend"] = "cpu"
    return fig.to_png(**kw)


def _render_svg(fig: Any, **kwargs: Any) -> str:
    """Render a figure to a native vector SVG string."""
    return fig.to_svg(**kwargs)


def _render_pdf(fig: Any, **kwargs: Any) -> bytes:
    """Render a figure to native vector PDF bytes."""
    return fig.to_pdf(**kwargs)


def _render_typst(fig: Any, **kwargs: Any) -> str:
    """Render a figure to native Typst markup."""
    return fig.to_typst(**kwargs)


def _render_html(fig: Any, **kwargs: Any) -> str:
    """Render a figure to standalone interactive HTML/WASM."""
    return fig.to_html(**kwargs)


def _render_gpui(fig: Any, **kwargs: Any) -> Any:
    """Display a figure in an interactive native Zed GPUI 0.3 window."""
    kw = dict(kwargs)
    kw.setdefault("window", True)
    return fig.show(**kw)


def _render_matplotlib(fig: Any, **kwargs: Any) -> Any:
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
        mpl_fig = fig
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
    ax = mpl_fig.add_axes([0.0, 0.0, 1.0, 1.0])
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


def _resolve_backend_name(name: str) -> str:
    key = _normalize_key(name)
    if key in _REGISTRY:
        return key
    aliased = _BACKEND_ALIASES.get(key)
    if aliased is not None and aliased in _REGISTRY:
        return aliased
    raise ValueError(
        _rosti_error(
            "backend",
            f"Unknown backend {name!r}; expected one of {list_backends()}",
            value=name,
            candidates=list_backends(),
        )
    )


def register_backend(
    name: str,
    renderer: Callable[..., Any],
    *,
    mime_type: str = "application/octet-stream",
    file_ext: str | None = None,
    interactive: bool = False,
    description: str = "",
) -> BackendSpec:
    """Register (or replace) a rendering backend in the global registry."""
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
    """Remove a backend from the global registry."""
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
            import sys as _sys

            _fig_mod = _sys.modules.get("plotato.figure")
            if _fig_mod is not None:
                _fig_mod._CURRENT_BACKEND = "wgpu"


def list_backends() -> list[str]:
    """Return the names of all registered rendering backends."""
    return list(_REGISTRY.keys())


def get_backend() -> str:
    """Return the currently active rendering backend name."""
    rc_backend = rc.get("backend")
    if isinstance(rc_backend, str):
        key = rc_backend.strip().lower()
        if key in _REGISTRY:
            return key
        aliased = _BACKEND_ALIASES.get(key)
        if aliased is not None and aliased in _REGISTRY:
            return aliased
    return _ACTIVE_BACKEND


def set_backend(name: str) -> str:
    """Switch the active rendering backend and sync ``rc['backend']``."""
    global _ACTIVE_BACKEND
    canonical = _resolve_backend_name(name)
    _ACTIVE_BACKEND = canonical
    rc["backend"] = canonical
    import sys as _sys

    _fig_mod = _sys.modules.get("plotato.figure")
    if _fig_mod is not None:
        _fig_mod._CURRENT_BACKEND = canonical
    return canonical


def get_backend_spec(name: str | None = None) -> BackendSpec:
    """Return the ``BackendSpec`` for ``name`` (or the active backend if ``None``)."""
    target = get_backend() if name is None else _resolve_backend_name(name)
    return _REGISTRY[target]


@contextmanager
def backend_context(name: str) -> Iterator[str]:
    """Temporarily switch the active rendering backend inside a ``with`` block."""
    import sys as _sys

    prev = get_backend()
    prev_explicit = rc.is_explicit("backend")
    _fig_mod = _sys.modules.get("plotato.figure")
    prev_fig_backend = (
        getattr(_fig_mod, "_CURRENT_BACKEND", None) if _fig_mod is not None else None
    )
    canonical = set_backend(name)
    try:
        yield canonical
    finally:
        set_backend(prev)
        _fig_mod_after = _sys.modules.get("plotato.figure")
        if prev_fig_backend is not None and _fig_mod_after is not None:
            _fig_mod_after._CURRENT_BACKEND = prev_fig_backend
        if not prev_explicit:
            rc._explicit.discard("backend")


def render_figure(fig: Any, backend: str | None = None, **kwargs: Any) -> Any:
    """Dispatch rendering of ``fig`` to ``backend`` (or the active backend if ``None``)."""
    spec = get_backend_spec(backend)
    return spec.renderer(fig, **kwargs)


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
        "wasm",
        _render_html,
        mime_type="text/html",
        file_ext=".html",
        interactive=True,
        description="Standalone interactive WASM/HTML viewer",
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
    "list_backends",
    "get_backend_spec",
    "register_backend",
    "unregister_backend",
    "backend_context",
    "render_figure",
]
