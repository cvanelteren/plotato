"""Context managers and sub-views for rc configuration."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableMapping
from typing import TYPE_CHECKING, Any

from ._rc_aliases import _canonical_key

if TYPE_CHECKING:
    from .rc import RcConfigurator


class _RcContext:
    """Context manager returned by `rc.context(...)` that restores prior `rc` state on exit."""

    def __init__(
        self, configurator: RcConfigurator, updates: dict[str, object]
    ) -> None:
        self._rc = configurator
        self._updates = updates
        self._saved_values: dict[str, object] = {}
        self._saved_explicit: set[str] = set()
        self._ctx_dict: dict[str, Any] = {}

    def _restore(self) -> None:
        if self._rc._context_stack and self._rc._context_stack[-1] is self._ctx_dict:
            self._rc._context_stack.pop()
        dict.clear(self._rc)
        dict.update(self._rc, self._saved_values)
        self._rc._explicit = self._saved_explicit
        object.__setattr__(self._rc, "_theme_override_cache", None)

    def __enter__(self) -> RcConfigurator:
        self._saved_values = dict.copy(self._rc)
        self._saved_explicit = set(self._rc._explicit)
        self._ctx_dict = {}
        self._rc._context_stack.append(self._ctx_dict)
        try:
            for key, value in self._updates.items():
                self._rc[key] = value
                self._ctx_dict[_canonical_key(key)] = value
        except BaseException:
            self._restore()
            raise
        return self._rc

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._restore()


class _StyleContext(str):
    """Theme-name string returned by ``use_style()`` that also acts as a context manager.

    Calling ``plt.use_style(style)`` applies the requested style immediately and
    returns a ``str`` subclass equal to the active theme name. When entered with
    ``with plt.use_style(style):``, exiting the block restores the exact prior
    ``rc`` values, explicit-override keys, and theme cache.
    """

    _rc: RcConfigurator
    _saved_values: dict[str, Any]
    _saved_explicit: set[str]
    _restored: bool

    def __new__(
        cls,
        theme_name: str,
        configurator: RcConfigurator,
        saved_values: dict[str, object],
        saved_explicit: set[str],
    ) -> _StyleContext:
        obj = super().__new__(cls, theme_name)
        obj._rc = configurator
        obj._saved_values = saved_values
        obj._saved_explicit = saved_explicit
        obj._restored = False
        return obj

    def _restore(self) -> None:
        if self._restored:
            return
        self._restored = True
        dict.clear(self._rc)
        dict.update(self._rc, self._saved_values)
        self._rc._explicit = set(self._saved_explicit)
        object.__setattr__(self._rc, "_theme_override_cache", None)

    def __enter__(self) -> _StyleContext:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._restore()


class _RcSubView(MutableMapping[str, object]):
    """Live synchronized dict-like sub-view (`rc_ultraplot` / `rc_matplotlib`) over `RcConfigurator`."""

    def __init__(
        self,
        configurator: RcConfigurator,
        name: str,
        keys: tuple[str, ...],
        *,
        extra_aliases: Mapping[str, str] | None = None,
    ) -> None:
        self._rc = configurator
        self._name = name
        self._keys = keys
        self._key_set = frozenset(keys)
        self._lower_map: dict[str, str] = {k.lower(): k for k in keys}
        if extra_aliases:
            for alias, target in extra_aliases.items():
                if target in self._key_set:
                    self._lower_map[alias.lower()] = target

    def _resolve_key(self, key: object) -> str:
        if not isinstance(key, str):
            raise KeyError(f"Invalid rc key {key!r}; expected str")
        if key in self._key_set:
            return key
        low = key.strip().lower()
        resolved = self._lower_map.get(low)
        if resolved is None:
            raise KeyError(f"Unknown {self._name} key: {key!r}")
        return resolved

    def __len__(self) -> int:
        return len(self._keys)

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return key in self._key_set or key.strip().lower() in self._lower_map

    def __getitem__(self, key: str) -> Any:
        resolved = self._resolve_key(key)
        return self._rc[resolved]

    def __setitem__(self, key: str, value: object) -> None:
        resolved = self._resolve_key(key)
        self._rc[resolved] = value

    def __delitem__(self, key: str) -> None:
        self._resolve_key(key)
        raise RuntimeError(f"{self._name} keys cannot be deleted; use rc.reset()")

    def find(self, key: str, context: bool = False) -> object:
        """Return the setting for `key` if it belongs to this view, else `None`."""
        if key not in self:
            return None
        return self._rc.find(self._resolve_key(key), context=context)

    def fill(
        self, props: Mapping[str, object], context: bool = False
    ) -> dict[str, Any]:
        """Resolve `{target_kwarg: rc_key}` mappings for keys in this view."""
        if not isinstance(props, Mapping):
            raise TypeError(f"fill expects a mapping, got {type(props).__name__}")
        out: dict[str, object] = {}
        for target_key, rc_key in props.items():
            if isinstance(rc_key, str) and rc_key in self:
                val = self._rc.find(self._resolve_key(rc_key), context=context)
                if val is not None:
                    out[str(target_key)] = val
        return out

    def category(
        self, prefix: str, *, trimcat: bool = True, context: bool = False
    ) -> dict[str, object]:
        """Return view settings beginning with `prefix + '.'`."""
        cat = str(prefix).strip().rstrip(".")
        head = f"{cat}."
        out: dict[str, object] = {}
        for k in self._keys:
            if not k.startswith(head):
                continue
            val = self._rc.find(k, context=context)
            if val is None:
                continue
            out[k[len(head) :] if trimcat else k] = val
        return out

    def context(self, *args: object, **kwargs: object) -> _RcContext:
        """Delegate to `rc.context(...)`."""
        return self._rc.context(*args, **kwargs)

    def to_dict(self) -> dict[str, object]:
        """Return a plain `dict` snapshot of this view."""
        return {k: self._rc[k] for k in self._keys}

    def copy(self) -> dict[str, Any]:
        """Return a shallow `dict` copy of this view."""
        return self.to_dict()

    def __repr__(self) -> str:
        return f"{self._name}({self.to_dict()!r})"
