"""IPython / Jupyter / Zed REPL `%megaplot` magic command.

Usage inside a Zed ``# %%`` Jupytext cell or Jupyter notebook::

    %load_ext megaplot          # optional — auto-registered on `import megaplot`
    %megaplot gpui              # fig.show() opens non-blocking native Zed gpui 0.3 windows
    %megaplot inline            # fig.show() renders inline (auto GPU PNG + SVG/HTML)
    %megaplot png               # inline 150 DPI GPU PNG (ideal for Zed REPL)
    %megaplot svg               # inline vector SVG
    %megaplot html              # inline interactive zero-JS HTML (hover/zoom/3D orbit)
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


def handle_megaplot_magic(line: str) -> str:
    """Parse and apply a ``%megaplot <mode>`` magic command string."""
    tokens = [tok.strip().lower() for tok in line.split() if tok.strip()]
    if not tokens:
        msg = (
            f"MegaPlot display: show_mode={get_show_mode()!r}, "
            f"notebook_format={get_notebook_format()!r}, backend={get_backend()!r}"
        )
        print(msg)
        return msg

    for tok in tokens:
        if tok in ("gpui", "window", "desktop", "native", "qt"):
            set_show_mode("gpui")
        elif tok in ("inline",):
            set_show_mode("inline")
            set_notebook_format("auto")
        elif tok in ("auto",):
            set_show_mode("auto")
            set_notebook_format("auto")
        elif tok in ("png", "svg", "html"):
            set_show_mode("inline")
            set_notebook_format(tok)
        elif tok in ("wgpu-fast", "wgpu_fast", "fast", "wgpu-quality", "wgpu_quality", "quality", "typst", "typ", "latex", "pdf"):
            set_backend(tok)
        else:
            raise ValueError(
                f"Unknown %megaplot option {tok!r}; expected one of "
                "gpui, window, inline, auto, png, svg, html, wgpu-fast, wgpu-quality, typst"
            )

    msg = (
        f"MegaPlot display updated: show_mode={get_show_mode()!r}, "
        f"notebook_format={get_notebook_format()!r}, backend={get_backend()!r}"
    )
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
