"""Mapping, file I/O, and context methods for RcConfigurator."""

from __future__ import annotations

import logging

import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TYPE_CHECKING, cast

from ._rc_aliases import (
    _MISSING,
    _TICK_PROPAGATION,
    _canonical_key,
    _format_rc_value,
    _parse_rc_scalar,
)
from ._rc_context import _RcContext, _RcSubView
from ._rc_defaults_mpl import _DEFAULT_RC as _DEFAULT_RC

if TYPE_CHECKING:
    from .rc import RcConfigurator


if TYPE_CHECKING:
    from ._typing_hosts import _RcConfiguratorMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


class _RcConfiguratorMappingMixin(_MixinBase):
    """Mixin providing methods for ``RcConfigurator``."""

    def __init__(self, defaults: Mapping[str, object] | None = None) -> None:
        initial = dict(_DEFAULT_RC) if defaults is None else dict(defaults)
        super().__init__(initial)
        object.__setattr__(self, "_explicit", set())
        object.__setattr__(self, "_context_stack", [])
        object.__setattr__(self, "_theme_override_cache", None)

    @property
    def defaults(self) -> dict[str, object]:
        """Return a shallow copy of the built-in UltraPlot default `rc` values."""
        return dict(_DEFAULT_RC)

    @property
    def rc_ultraplot(self) -> _RcSubView:
        """Synchronized UltraPlot-domain view wrapping this configurator."""
        return sys.modules["plotato.rc"].rc_ultraplot

    @property
    def rc_matplotlib(self) -> _RcSubView:
        """Synchronized Matplotlib-domain view wrapping this configurator."""
        return sys.modules["plotato.rc"].rc_matplotlib

    @property
    def changed(self) -> dict[str, object]:
        """Return a dict of settings whose values currently differ from built-in defaults."""
        diff: dict[str, object] = {}
        for k, v in self.items():
            if k not in _DEFAULT_RC or v != _DEFAULT_RC[k]:
                diff[k] = v
        return diff

    def is_explicit(self, key: str) -> bool:
        """Return ``True`` if ``key`` was explicitly modified by the user or an active ``rc.context``.

        Parameters
        ----------
        key : str
            Configuration key name (UltraPlot or Matplotlib alias).

        Returns
        -------
        bool
            ``True`` if ``key`` has been explicitly assigned since initialization
            or the last ``reset()``, else ``False``.
        """
        explicit = self._explicit
        if not explicit:
            return False
        return _canonical_key(key) in explicit

    def __getitem__(self, key: str) -> Any:
        return dict.__getitem__(self, _canonical_key(key))

    def __setitem__(self, key: str, value: Any) -> None:
        canon = _canonical_key(key)
        if canon == "text.mode":
            if not isinstance(value, str):
                raise ValueError(
                    f"Invalid text.mode {value!r}; expected 'mathtext', 'typst', or 'plain'"
                )
            norm_mode = value.strip().lower()
            if norm_mode not in ("mathtext", "typst", "plain"):
                raise ValueError(
                    f"Invalid text.mode {value!r}; expected 'mathtext', 'typst', or 'plain'"
                )
            value = norm_mode
        elif canon == "text.usetypst":
            if not isinstance(value, bool):
                raise ValueError(
                    f"Invalid text.usetypst {value!r}; expected a bool (True or False)"
                )
        elif canon == "text.typst.preamble":
            if value is None:
                value = ""
            elif not isinstance(value, str):
                raise ValueError(
                    f"Invalid text.typst.preamble {value!r}; expected a str"
                )
        if canon == "cycle" and value is not None:
            if isinstance(value, (int, float, bool)):
                raise ValueError(f"Invalid cycle specification: {value!r}")
            if not hasattr(value, "by_key"):
                from .colors import Cycle

                try:
                    Cycle(value)
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid cycle specification: {value!r}") from exc
        super().__setitem__(canon, value)
        self._explicit.add(canon)
        object.__setattr__(self, "_theme_override_cache", None)
        if canon in _TICK_PROPAGATION:
            for sub in _TICK_PROPAGATION[canon]:
                super().__setitem__(sub, value)
                self._explicit.add(sub)
        if self._context_stack:
            self._context_stack[-1][canon] = value
            if canon in _TICK_PROPAGATION:
                for sub in _TICK_PROPAGATION[canon]:
                    self._context_stack[-1][sub] = value

    def __delitem__(self, key: str) -> None:
        canon = _canonical_key(key)
        super().__delitem__(canon)
        self._explicit.discard(canon)
        object.__setattr__(self, "_theme_override_cache", None)

    def __contains__(self, key: object) -> bool:
        if isinstance(key, str):
            return super().__contains__(_canonical_key(key))
        return super().__contains__(key)

    def __getattr__(self, attr: str) -> object:
        if attr.startswith("_"):
            raise AttributeError(attr)
        canon = _canonical_key(attr)
        if super().__contains__(canon):
            return super().__getitem__(canon)
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute or rc key {attr!r}"
        )

    def __setattr__(self, attr: str, value: object) -> None:
        if attr.startswith("_") or attr in type(self).__dict__:
            object.__setattr__(self, attr, value)
        else:
            self[attr] = value

    def get(self, key: str, default: object = None) -> Any:
        """Return the value for ``key`` (resolving aliases) or ``default`` if absent.

        Parameters
        ----------
        key : str
            Configuration key name or alias.
        default : Any, default: None
            Fallback value returned when ``key`` is not present.

        Returns
        -------
        Any
            Configured value for ``key``, or ``default``.
        """
        return dict.get(self, _canonical_key(key), default)

    def pop(self, key: str, default: object = _MISSING) -> Any:
        """Remove ``key`` (resolving aliases) and return its value.

        Parameters
        ----------
        key : str
            Configuration key name or alias to remove.
        default : Any, optional
            Fallback value returned when ``key`` is absent. Raises ``KeyError``
            when omitted and ``key`` is missing.

        Returns
        -------
        Any
            Removed value for ``key``, or ``default`` if provided.
        """
        canon = _canonical_key(key)
        self._explicit.discard(canon)
        object.__setattr__(self, "_theme_override_cache", None)
        if default is _MISSING:
            return super().pop(canon)
        return super().pop(canon, default)

    def setdefault(self, key: str, default: object = None) -> Any:
        """Insert ``key`` with ``default`` if absent and return its value.

        Parameters
        ----------
        key : str
            Configuration key name or alias.
        default : Any, default: None
            Value stored under ``key`` if ``key`` is not currently present.

        Returns
        -------
        Any
            Existing or newly inserted value for ``key``.
        """
        canon = _canonical_key(key)
        if canon not in self:
            self[canon] = default
        return self[canon]

    def update(self, *args: Any, **kwargs: Any) -> None:
        """Update multiple configuration keys from a mapping/iterable and keyword arguments.

        Parameters
        ----------
        *args : Mapping[str, object] or Iterable[tuple[str, Any]]
            Optional single mapping or iterable of ``(key, value)`` pairs.
        **kwargs : Any
            Additional ``key=value`` pairs validated and stored via ``__setitem__``.

        Raises
        ------
        TypeError
            If more than one positional argument is supplied.
        """
        if len(args) > 1:
            raise TypeError(
                f"update expected at most 1 positional argument, got {len(args)}"
            )
        if args:
            other = args[0]
            items = other.items() if isinstance(other, Mapping) else other
            for key, value in items:
                self[key] = value
        for key, value in kwargs.items():
            self[key] = value

    def find(self, key: str, context: bool = False) -> Any:
        """Return a single setting value, or ``None`` if absent.

        Parameters
        ----------
        key : str
            Configuration key name or alias.
        context : bool, default: False
            If ``True``, search only active ``rc.context(...)`` overrides and
            return ``None`` if ``key`` was not set within any active context.

        Returns
        -------
        Any
            Resolved configuration value or ``None``.
        """
        canon = _canonical_key(key)
        if context:
            for ctx_dict in reversed(self._context_stack):
                if canon in ctx_dict:
                    return ctx_dict[canon]
            return None
        return super().get(canon, None)

    def fill(
        self, props: Mapping[str, object], context: bool = False
    ) -> dict[str, Any]:
        """Resolve ``{target_kwarg: rc_key}`` mappings into a new dict of current rc values.

        Parameters
        ----------
        props : Mapping[str, object]
            Mapping from destination keyword name to rc key string.
        context : bool, default: False
            If ``True``, look up values only in active ``rc.context(...)`` scopes.

        Returns
        -------
        dict[str, Any]
            Dictionary containing resolved non-``None`` values keyed by target name.

        Raises
        ------
        TypeError
            If ``props`` is not a ``Mapping``.
        """
        if not isinstance(props, Mapping):
            raise TypeError(
                f"fill expects a mapping of target keys to rc keys, got {type(props).__name__}"
            )
        out: dict[str, object] = {}
        for target_key, rc_key in props.items():
            if isinstance(rc_key, str):
                val = self.find(rc_key, context=context)
                if val is not None:
                    out[str(target_key)] = val
        return out

    def category(
        self,
        prefix: str,
        *,
        trimcat: bool = True,
        context: bool = False,
    ) -> dict[str, object]:
        """Return settings beginning with ``prefix + '.'`` (with ``prefix.`` trimmed by default).

        Parameters
        ----------
        prefix : str
            Leading category namespace (for example ``"axes"``, ``"grid"``, or
            ``"font"``).
        trimcat : bool, default: True
            If ``True``, strip the leading ``"<prefix>."`` from returned keys.
        context : bool, default: False
            If ``True``, include only keys modified in an active ``rc.context``.

        Returns
        -------
        dict[str, Any]
            Dictionary of matching rc settings.
        """
        cat = str(prefix).strip().rstrip(".")
        head = f"{cat}."
        out: dict[str, object] = {}
        for k in self:
            if not isinstance(k, str) or not k.startswith(head):
                continue
            val = self.find(k, context=context)
            if val is None:
                continue
            out_key = k[len(head) :] if trimcat else k
            out[out_key] = val
        return out

    def save(
        self,
        path: str | os.PathLike[str] | None = None,
        user: bool = True,
        comment: bool = True,
    ) -> Path:
        """Save current configuration to a ``plotatorc`` YAML-like ``key: value`` file.

        Parameters
        ----------
        path : str or os.PathLike[str], optional
            Destination file or directory path. Defaults to ``./plotatorc``; if
            a directory is passed, writes ``<dir>/plotatorc``.
        user : bool, default: True
            If ``True``, emit modified user settings uncommented at the top of
            the file before default entries.
        comment : bool, default: True
            If ``True``, prefix unmodified default entries with ``"# "``.

        Returns
        -------
        pathlib.Path
            Resolved path to the written ``plotatorc`` file.
        """
        target = (
            Path("plotatorc")
            if path is None
            else Path(os.path.expanduser(os.fspath(path)))
        )
        if target.is_dir():
            target = target / "plotatorc"
        target.parent.mkdir(parents=True, exist_ok=True)

        changed = self.changed if user else {}
        lines = ["# Plotato runtime configuration (plotatorc)\n"]
        if changed:
            lines.append("# Modified settings\n")
            for k in sorted(changed):
                lines.append(f"{k}: {_format_rc_value(changed[k])}\n")
            lines.append("\n")

        lines.append("# Default settings\n")
        for k in sorted(_DEFAULT_RC):
            if k in changed:
                continue
            prefix = "# " if comment else ""
            lines.append(f"{prefix}{k}: {_format_rc_value(_DEFAULT_RC[k])}\n")

        target.write_text("".join(lines), encoding="utf-8")
        return target

    def load(self, path: str | os.PathLike[str] | None = None) -> RcConfigurator:
        """Load settings from a ``plotatorc`` or ``ultraplotrc`` ``key: value`` file.

        Parameters
        ----------
        path : str or os.PathLike[str], optional
            Explicit path to a configuration file. When ``None``, searches
            standard project and home-directory locations and silently returns
            ``self`` if none exist.

        Returns
        -------
        RcConfigurator
            This configurator instance updated in place.

        Raises
        ------
        FileNotFoundError
            If an explicit ``path`` is supplied and does not exist.
        """
        if path is not None:
            target = Path(os.path.expanduser(os.fspath(path)))
            if not target.is_file():
                raise FileNotFoundError(f"rc file not found: {target}")
        else:
            candidates = [
                Path("plotatorc"),
                Path(".plotatorc"),
                Path("ultraplotrc"),
                Path.home() / ".plotatorc",
                Path.home() / ".config" / "plotato" / "plotatorc",
                Path.home() / ".plotato" / "plotatorc",
                Path.home() / ".ultraplot" / "ultraplotrc",
                Path.home() / ".ultraplotrc",
            ]
            target = next((p for p in candidates if p.is_file()), None)  # type: ignore[assignment]
            if target is None:
                return cast("RcConfigurator", self)

        text = target.read_text(encoding="utf-8")
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                continue
            k_part, v_part = line.split(":", 1)
            key = k_part.strip()
            if not key:
                continue
            try:
                self[key] = _parse_rc_scalar(v_part)
            except (KeyError, TypeError, ValueError) as _exc:
                _LOGGER.debug(
                    "_rc_configurator.load: suppressed %s: %s",
                    type(_exc).__name__,
                    _exc,
                )
                continue
        return cast("RcConfigurator", self)

    def reset(self) -> RcConfigurator:
        """Restore all ``rc`` settings to their built-in UltraPlot defaults.

        Returns
        -------
        RcConfigurator
            This configurator instance after clearing overrides and caches.
        """
        dict.clear(self)
        dict.update(self, _DEFAULT_RC)
        self._explicit.clear()
        object.__setattr__(self, "_theme_override_cache", None)
        return cast("RcConfigurator", self)

    def context(self, *args: Any, **kwargs: Any) -> _RcContext:
        """Temporarily override ``rc`` settings inside a ``with rc.context(...):`` block.

        Accepts a mapping/iterable positional argument, keyword arguments, or
        both, and restores previous values and explicitness flags on exit.

        Parameters
        ----------
        *args : Mapping[str, object] or Iterable[tuple[str, Any]]
            Optional single mapping or iterable of ``(key, value)`` overrides.
        **kwargs : Any
            Additional keyword overrides (for example ``grid=True`` or
            ``cycle="okabe"``).

        Returns
        -------
        _RcContext
            Context manager applying the requested temporary rc overrides.

        Raises
        ------
        TypeError
            If more than one positional argument is supplied.
        """
        if len(args) > 1:
            raise TypeError(
                f"context expected at most 1 positional argument, got {len(args)}"
            )
        updates = {}
        if args:
            other = args[0]
            items = other.items() if isinstance(other, Mapping) else other
            for key, value in items:
                updates[_canonical_key(key)] = value
        for key, value in kwargs.items():
            updates[_canonical_key(key)] = value
        return _RcContext(cast("RcConfigurator", self), updates)

    def _is_modified(self, *keys: str) -> tuple[bool, object]:
        for k in keys:
            canon = _canonical_key(k)
            if self.is_explicit(canon) or (
                canon in self
                and canon in _DEFAULT_RC
                and self[canon] != _DEFAULT_RC[canon]
            ):
                return True, self[canon]
        return False, None
