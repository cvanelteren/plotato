"""Optional xarray plotting accessor and FacetGrid helper powered by Plotato.

Zero hard runtime dependency on `xarray`: works both via explicit
``plotato.xarray_plot(da, ...)`` and via ``da.plotato(...)`` / ``ds.plotato(...)``
after calling ``plotato.register_xarray_accessor()``.

Examples
--------
>>> import numpy as np
>>> import xarray as xr
>>> import plotato as plt
>>> t = np.linspace(0.0, 24.0, 49)
>>> da = xr.DataArray(290.0 + 4.0 * np.sin(2.0 * np.pi * t / 24.0), coords={"time": t}, dims=("time",), attrs={"long_name": "Air temperature", "units": "K"})
>>> fig, ax = plt.subplots()
>>> plt.xarray_plot(da, ax=ax)
>>> assert len(fig.to_svg()) > 0
"""

from __future__ import annotations

from collections.abc import Sequence

from ._xarray_accessor_classes import (
    _REGISTERED_NAMES,  # noqa: F401
    DataArrayPlotatoAccessor,
    DatasetPlotatoAccessor,
    register_xarray_accessor,
)
from ._xarray_accessor_plot import (
    _SimpleDataArray,  # noqa: F401
    xarray_plot,
)

__all__: Sequence[str] = (
    "DataArrayPlotatoAccessor",
    "DatasetPlotatoAccessor",
    "register_xarray_accessor",
    "xarray_plot",
)
