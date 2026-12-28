"""IPython / Jupyter / Jupytext / Marimo / Zed REPL `%plotato` magic command.

Usage inside a Zed ``# %%`` Jupytext cell or Jupyter notebook::

    %load_ext plotato          # optional — auto-registered on `import plotato`
    %plotato gpui              # fig.show() opens non-blocking native Zed gpui 0.3 windows
    %plotato window            # alias for gpui
    %plotato inline            # inline vector SVG display, disables auto-window
    %plotato svg               # inline vector SVG display, disables auto-window
    %plotato png               # inline GPU PNG display, disables auto-window
    %plotato retina            # inline 2x DPI retina PNG display, disables auto-window
    %plotato html              # inline interactive HTML/WASM display, disables auto-window
    %plotato interactive       # alias for html
    %plotato status            # report active backend, show_mode, and inlineformat
    %plotato wgpu-fast         # switch active GPU rendering backend to wgpu-fast
    %plotato typst             # switch active vector backend to Typst LaTeX math
"""

from __future__ import annotations

import logging
import sys
from typing import Any


from .rc import rc

_LOGGER = logging.getLogger("plotato")

_BACKEND_TOKENS = frozenset(
    {
        "wgpu-fast",
        "wgpu_fast",
        "fast",
        "wgpu-quality",
        "wgpu_quality",
        "quality",
        "cpu",
        "cpu-raster",
        "cpu_raster",
        "tiny-skia",
        "tiny_skia",
        "skia",
        "typst",
        "typ",
        "latex",
        "pdf",
    }
)


def _format_status(prefix: str) -> str:
    from .figure import get_backend, get_notebook_format, get_show_mode

    inline_fmt = rc.get("inlineformat") or get_notebook_format()
    return (
        f"{prefix}: show_mode={get_show_mode()!r}, "
        f"inlineformat={inline_fmt!r}, backend={get_backend()!r}"
    )


def handle_plotato_magic(line: str = "") -> str:
    """Parse and apply a ``%plotato <mode>`` magic command string.

    Parameters
    ----------
    line : str, default ''
        Whitespace-separated magic tokens such as ``"gpui"``, ``"inline"``, ``"svg"``,
        ``"png"``, ``"retina"``, ``"html"``, ``"auto"``, ``"status"``, ``"wgpu-fast"``,
        ``"wgpu-quality"``, ``"cpu"``, or ``"typst"``.

    Returns
    -------
    str
        Formatted status summary reporting active ``show_mode``, ``inlineformat``,
        and ``backend``.
    """
    from .figure import set_backend, set_notebook_format, set_show_mode

    tokens = [tok.strip().lower() for tok in line.split() if tok.strip()]
    if not tokens or tokens == ["status"]:
        msg = _format_status("Plotato display")
        print(msg)
        return msg

    for tok in tokens:
        if tok == "status":
            continue
        if tok in ("gpui", "window", "desktop", "native", "qt"):
            set_show_mode("gpui")
        elif tok in ("inline", "svg"):
            set_show_mode("inline")
            rc["inlineformat"] = "svg"
            set_notebook_format("svg")
        elif tok == "png":
            set_show_mode("inline")
            rc["inlineformat"] = "png"
            set_notebook_format("png")
        elif tok in ("retina", "png2x"):
            set_show_mode("inline")
            rc["inlineformat"] = "retina"
            set_notebook_format("png")
        elif tok in ("html", "interactive", "wasm"):
            set_show_mode("inline")
            rc["inlineformat"] = "html"
            set_notebook_format("html")
        elif tok == "auto":
            set_show_mode("auto")
            rc["inlineformat"] = "auto"
            set_notebook_format("auto")
        elif tok in _BACKEND_TOKENS:
            set_backend(tok)
        else:
            raise ValueError(
                f"Unknown %plotato option {tok!r}; expected one of "
                "gpui, window, inline, svg, png, retina, html, interactive, "
                "auto, status, wgpu-fast, wgpu-quality, cpu, typst"
            )

    msg = _format_status("Plotato display updated")
    print(msg)
    return msg


def load_ipython_extension(ipython: Any) -> None:
    """Register the ``%plotato`` line magic with an IPython, Jupyter, or Zed REPL shell.

    Parameters
    ----------
    ipython : InteractiveShell
        Active IPython shell object exposing ``register_magic_function(...)``.
    """
    ipython.register_magic_function(
        handle_plotato_magic, magic_kind="line", magic_name="plotato"
    )


def try_auto_register_magic() -> bool:
    """Silently register ``%plotato`` when Plotato is imported inside an active IPython shell.

    Returns
    -------
    bool
        ``True`` if an active IPython shell was found and the magic was registered,
        otherwise ``False``.
    """
    ip_mod = sys.modules.get("IPython")
    if ip_mod is None:
        return False
    try:
        get_ipython = getattr(ip_mod, "get_ipython", None)
        ip = get_ipython() if callable(get_ipython) else None
        if ip is not None and hasattr(ip, "register_magic_function"):
            load_ipython_extension(ip)
            return True
    except Exception:  # plotato-broad-except: IPython extension registration
        _LOGGER.debug("IPython magic auto-registration failed", exc_info=True)
    return False
