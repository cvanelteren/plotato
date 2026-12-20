"""IPython / Jupyter / Jupytext / Marimo / Zed REPL `%megaplot` magic command.

Usage inside a Zed ``# %%`` Jupytext cell or Jupyter notebook::

    %load_ext megaplot          # optional — auto-registered on `import megaplot`
    %megaplot gpui              # fig.show() opens non-blocking native Zed gpui 0.3 windows
    %megaplot window            # alias for gpui
    %megaplot inline            # inline vector SVG display, disables auto-window
    %megaplot svg               # inline vector SVG display, disables auto-window
    %megaplot png               # inline GPU PNG display, disables auto-window
    %megaplot retina            # inline 2x DPI retina PNG display, disables auto-window
    %megaplot html              # inline interactive HTML/WASM display, disables auto-window
    %megaplot interactive       # alias for html
    %megaplot status            # report active backend, show_mode, and inlineformat
    %megaplot wgpu-fast         # switch active GPU rendering backend to wgpu-fast
    %megaplot typst             # switch active vector backend to Typst LaTeX math
"""

from __future__ import annotations

from typing import Any

from .figure import (
    get_backend,
    get_notebook_format,
    get_show_mode,
    set_backend,
    set_notebook_format,
    set_show_mode,
)
from .rc import rc

_BACKEND_TOKENS = frozenset(
    {
        "wgpu-fast",
        "wgpu_fast",
        "fast",
        "wgpu-quality",
        "wgpu_quality",
        "quality",
        "typst",
        "typ",
        "latex",
        "pdf",
    }
)


def _format_status(prefix: str) -> str:
    inline_fmt = rc.get("inlineformat") or get_notebook_format()
    return (
        f"{prefix}: show_mode={get_show_mode()!r}, "
        f"inlineformat={inline_fmt!r}, backend={get_backend()!r}"
    )


def handle_megaplot_magic(line: str = "") -> str:
    """Parse and apply a ``%megaplot <mode>`` magic command string."""
    tokens = [tok.strip().lower() for tok in line.split() if tok.strip()]
    if not tokens or tokens == ["status"]:
        msg = _format_status("MegaPlot display")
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
                f"Unknown %megaplot option {tok!r}; expected one of "
                "gpui, window, inline, svg, png, retina, html, interactive, "
                "auto, status, wgpu-fast, wgpu-quality, typst"
            )

    msg = _format_status("MegaPlot display updated")
    print(msg)
    return msg


def load_ipython_extension(ipython: Any) -> None:
    """Register the ``%megaplot`` line magic with an IPython / Jupyter / Zed REPL shell."""
    ipython.register_magic_function(handle_megaplot_magic, magic_kind="line", magic_name="megaplot")


def try_auto_register_magic() -> bool:
    """Silently register ``%megaplot`` when MegaPlot is imported inside an active IPython shell."""
    try:
        from IPython import get_ipython

        ip = get_ipython()
        if ip is not None and hasattr(ip, "register_magic_function"):
            load_ipython_extension(ip)
            return True
    except Exception:
        pass
    return False
