"""Top-level proxies, module wrapper, and vector transform helper for ``plotato``."""

from __future__ import annotations

import types
import warnings as _stdlib_warnings
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from ._plotato import (
    available_colormaps,
)
from ._plotato import (
    transform_vectors as _rust_transform_vectors,
)

if TYPE_CHECKING:
    from ._typing import ArrayLike
    from .colors import Colormap
    from .deprecations import (
        PlotatoDeprecationWarning as _PlotatoDeprecationWarning,
    )


class _WarningsProxy:
    """Wrapper around stdlib `warnings` exposing `UltraPlotWarning` for drop-in parity."""

    UltraPlotWarning = UserWarning
    if TYPE_CHECKING:
        PlotatoDeprecationWarning = _PlotatoDeprecationWarning

    def __getattr__(self, name: str) -> object:
        if name == "PlotatoDeprecationWarning":
            from .deprecations import PlotatoDeprecationWarning

            return PlotatoDeprecationWarning
        return getattr(_stdlib_warnings, name)

    def __repr__(self) -> str:
        return "<plotato.warnings proxy>"


warnings = _WarningsProxy()


class _ColormapsProxy:
    """Dictionary-like registry proxy returning `Colormap` instances by name."""

    def keys(self) -> list[str]:
        from .colors import _BUILTIN_COLORMAPS, _CUSTOM_CMAPS

        seen: set[str] = set()
        out: list[str] = []
        for candidate in (
            list(available_colormaps()),
            [canon for canon, _ in _BUILTIN_COLORMAPS.values()],
            list(_CUSTOM_CMAPS.keys()),
        ):
            for name in candidate:
                if name not in seen:
                    seen.add(name)
                    out.append(name)
        return out

    def get_cmap(self, name: str | Colormap | None = None) -> Colormap:
        from .colors import Colormap

        if name is None:
            from .rc import rc

            name = str(rc["cmap"])
        if isinstance(name, Colormap):
            return name
        return Colormap(name)

    def get(self, name: str, default: object = None) -> Colormap | Any:
        try:
            return self[name]
        except KeyError:
            return default

    def __getitem__(self, name: str) -> Colormap:
        from .colors import Colormap

        try:
            return Colormap(name)
        except (ValueError, TypeError) as exc:
            raise KeyError(name) from exc

    def __contains__(self, name: object) -> bool:
        from .colors import Colormap

        if not isinstance(name, str):
            return False
        try:
            Colormap(name)
            return True
        except (ValueError, TypeError):
            return False

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def __len__(self) -> int:
        return len(self.keys())

    def __repr__(self) -> str:
        return f"_ColormapsProxy({len(self)} colormaps)"


colormaps = _ColormapsProxy()


def transform_vectors(
    projection: str,
    lon: ArrayLike,
    lat: ArrayLike,
    u: ArrayLike,
    v: ArrayLike,
    *,
    center_lon: float | None = None,
    center_lat: float | None = None,
) -> tuple[object, object]:
    """Rotate zonal/meridional ``(u, v)`` vectors into a geographic map projection's tangent frame.

    Uses Plotato's pure-Rust 3D unit-sphere finite-difference Jacobian pushforward to preserve
    true vector magnitude and exact local geodesic tangent direction across all 51 projections,
    including near the poles and antimeridian.

    Parameters
    ----------
    projection : str
        Canonical projection name or alias (e.g. ``"npstere"``, ``"lcc"``, ``"robin"``).
    lon, lat : array-like
        Geographic longitudes and latitudes in degrees.
    u, v : array-like
        Zonal (eastward) and meridional (northward) vector components.
    center_lon, center_lat : float, optional
        Central longitude and latitude in degrees for parameterized projections.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Transformed ``(u_proj, v_proj)`` arrays matching the broadcasted input shape.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> lon = np.linspace(-120.0, 120.0, 9)
    >>> lat = np.linspace(-45.0, 45.0, 9)
    >>> u_proj, v_proj = plt.transform_vectors("robin", lon, lat, np.full_like(lon, 10.0), np.full_like(lat, 2.5))
    >>> assert u_proj.shape == lon.shape and v_proj.shape == lat.shape
    """
    import numpy as np

    lon_a, lat_a, u_a, v_a = np.broadcast_arrays(
        np.asarray(lon, dtype=np.float64),
        np.asarray(lat, dtype=np.float64),
        np.asarray(u, dtype=np.float64),
        np.asarray(v, dtype=np.float64),
    )
    shape = u_a.shape
    ut, vt = _rust_transform_vectors(
        projection,
        lon_a.ravel(),
        lat_a.ravel(),
        u_a.ravel(),
        v_a.ravel(),
        center_lon=center_lon,
        center_lat=center_lat,
    )
    return (
        np.asarray(ut, dtype=np.float64).reshape(shape),
        np.asarray(vt, dtype=np.float64).reshape(shape),
    )


# Top-level exports whose names match a submodule filename so submodule loading never shadows them.
_SHADOWED_SUBMODULES: dict[str, tuple[str, str]] = {
    "compose": (".compose", "compose"),
    "facet": (".facet", "facet"),
    "figure": (".figure", "figure"),
    "rc": (".rc", "rc"),
    "units": (".units", "units"),
}


class _PlotatoModule(types.ModuleType):
    """Package module protecting top-level exports shadowed by submodule names."""

    def __setattr__(self, name: str, value: object) -> None:
        shadow = _SHADOWED_SUBMODULES.get(name)
        if shadow is not None and isinstance(value, types.ModuleType):
            mod_name, attr_name = shadow
            if value.__name__ == f"{self.__name__}{mod_name}":
                resolved = getattr(value, attr_name, None)
                if resolved is not None:
                    super().__setattr__(name, resolved)
                    return
        super().__setattr__(name, value)
