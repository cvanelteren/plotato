"""UltraPlot-style global runtime configuration (`rc`) for Plotato."""

from __future__ import annotations

import logging

import os
from pathlib import Path
from typing import Any

from ._rc_aliases import _FONT_SCALINGS as _FONT_SCALINGS
from ._rc_aliases import _MATPLOTLIB_RC_KEYS as _MATPLOTLIB_RC_KEYS
from ._rc_aliases import _MISSING as _MISSING
from ._rc_aliases import _RC_ALIASES as _RC_ALIASES
from ._rc_aliases import _TICK_PROPAGATION as _TICK_PROPAGATION
from ._rc_aliases import _TRUTHY_ENV as _TRUTHY_ENV
from ._rc_aliases import _canonical_key as _canonical_key
from ._rc_aliases import _format_rc_value as _format_rc_value
from ._rc_aliases import _parse_rc_scalar as _parse_rc_scalar
from ._rc_aliases import _strip_inline_comment as _strip_inline_comment
from ._rc_configurator import _RcConfiguratorMappingMixin as _RcConfiguratorMappingMixin
from ._rc_context import _RcContext as _RcContext
from ._rc_context import _RcSubView as _RcSubView
from ._rc_context import _StyleContext as _StyleContext
from ._rc_defaults_core import _DEFAULT_RC_CORE as _DEFAULT_RC_CORE
from ._rc_defaults_mpl import _DEFAULT_RC as _DEFAULT_RC
from ._rc_defaults_mpl import _DEFAULT_RC_MPL as _DEFAULT_RC_MPL
from ._rc_keys import _ULTRAPLOT_RC_KEYS as _ULTRAPLOT_RC_KEYS
from ._rc_theme import _RcConfiguratorThemeMixin as _RcConfiguratorThemeMixin

_LOGGER = logging.getLogger("plotato")


class RcConfigurator(
    _RcConfiguratorMappingMixin, _RcConfiguratorThemeMixin, dict[str, Any]
):
    r"""Dict-like global configuration store with dot access, ``context(...)``, ``fill(...)``, and ``reset()``.

    Supports both UltraPlot short keys (such as ``"cycle"``, ``"font.size"``,
    ``"grid"``, ``"subplots.refwidth"``) and Matplotlib rcParams aliases
    (such as ``"axes.prop_cycle"``, ``"axes.grid"``, ``"lines.linewidth"``).

    Parameters
    ----------
    defaults : Mapping[str, Any], optional
        Initial key-value mapping populating the configurator. Defaults to
        Plotato's built-in UltraPlot-compatible defaults when ``None``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 4.0 * np.pi, 160)
    >>> with plt.rc.context({"font.size": 10.0, "grid": True, "cycle": "wada_kyoto"}):
    ...     fig, ax = plt.subplots(refwidth=3.6)
    ...     ax.plot(x, np.sin(x), label="sin")
    ...     ax.plot(x, np.cos(x), label="cos")
    ...     ax.format(xlabel=r"Phase ($\phi$, rad)", ylabel="Amplitude ($A$)")
    ...     svg = fig.to_svg()
    """


def load_plotatorc(path: str | os.PathLike[str] | None = None) -> RcConfigurator:
    """Explicitly load a ``plotatorc`` file into the global ``rc`` configurator.

    Parameters
    ----------
    path : str or os.PathLike[str], optional
        Path to the ``plotatorc`` file. Searches default locations when ``None``.

    Returns
    -------
    RcConfigurator
        The global ``rc`` configurator updated with settings from the file.
    """
    return rc.load(path)


def load_ultraplotrc(path: str | os.PathLike[str] | None = None) -> RcConfigurator:
    """Explicitly load an ``ultraplotrc`` file into the global ``rc`` configurator.

    Parameters
    ----------
    path : str or os.PathLike[str], optional
        Path to the ``ultraplotrc`` file. Searches default locations when ``None``.

    Returns
    -------
    RcConfigurator
        The global ``rc`` configurator updated with settings from the file.
    """
    return rc.load(path)


def load_user_rc(
    configurator: RcConfigurator | None = None,
    *,
    home_dir: str | os.PathLike[str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
) -> list[Path]:
    """Load user and project ``plotatorc`` / ``ultraplotrc`` files into ``configurator``.

    Searches (in increasing precedence):
    ``~/.ultraplot/ultraplotrc``, ``~/.ultraplotrc``,
    ``~/.config/plotato/plotatorc``, ``~/.plotato/plotatorc``, ``~/.plotatorc``,
    ``./ultraplotrc``, ``./.ultraplotrc``,
    ``./plotatorc``, ``./.plotatorc``,
    and finally the path in ``$PLOTATORC`` if set.

    Respects ``PLOTATO_NO_RC=1`` and never fails if files are absent or contain
    unknown keys. If ``backend`` is configured on the global ``rc``, syncs the
    active rendering backend.

    Parameters
    ----------
    configurator : RcConfigurator, optional
        Target configurator to populate. Defaults to the global ``rc`` instance.
    home_dir : str or os.PathLike[str], optional
        Override for the user's home directory (useful for isolated tests).
    cwd : str or os.PathLike[str], optional
        Override for the current working directory when searching project files.

    Returns
    -------
    list[pathlib.Path]
        Ordered list of configuration file paths actually found and loaded.
    """
    if os.environ.get("PLOTATO_NO_RC", "").strip().lower() in _TRUTHY_ENV:
        return []

    target_rc = rc if configurator is None else configurator
    home = (
        Path.home()
        if home_dir is None
        else Path(os.path.expanduser(os.fspath(home_dir)))
    )
    local = Path.cwd() if cwd is None else Path(os.path.expanduser(os.fspath(cwd)))

    candidates = [
        home / ".ultraplot" / "ultraplotrc",
        home / ".ultraplotrc",
        home / ".config" / "plotato" / "plotatorc",
        home / ".plotato" / "plotatorc",
        home / ".plotatorc",
        local / "ultraplotrc",
        local / ".ultraplotrc",
        local / "plotatorc",
        local / ".plotatorc",
    ]
    env_rc = os.environ.get("PLOTATORC", "").strip()
    if env_rc:
        candidates.append(Path(os.path.expanduser(env_rc)))

    loaded: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if resolved in seen:
            continue
        seen.add(resolved)
        if not candidate.is_file():
            continue
        try:
            target_rc.load(candidate)
            loaded.append(candidate)
        except (OSError, KeyError, TypeError, ValueError) as _exc:
            _LOGGER.debug(
                "rc.load_user_rc: suppressed %s: %s", type(_exc).__name__, _exc
            )
            continue

    # Sync configured backend on global rc if explicitly set in any loaded rcfile
    if target_rc is rc and loaded and target_rc.is_explicit("backend"):
        backend_val = target_rc.get("backend")
        if isinstance(backend_val, str) and backend_val.strip():
            try:
                from . import backends as _backends_mod

                _backends_mod.set_backend(backend_val.strip())
            except (ImportError, KeyError, RuntimeError, TypeError, ValueError) as _exc:
                _LOGGER.debug(
                    "rc.load_user_rc: suppressed %s: %s", type(_exc).__name__, _exc
                )
    return loaded


rc = RcConfigurator()


rc_ultraplot = _RcSubView(
    rc,
    "rc_ultraplot",
    _ULTRAPLOT_RC_KEYS,
    extra_aliases={"abcloc": "abc.loc", "refwidth": "subplots.refwidth"},
)


rc_matplotlib = _RcSubView(rc, "rc_matplotlib", _MATPLOTLIB_RC_KEYS)


__all__ = [
    "rc",
    "rc_ultraplot",
    "rc_matplotlib",
    "RcConfigurator",
    "load_plotatorc",
    "load_ultraplotrc",
    "load_user_rc",
]
