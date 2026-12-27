"""Pandas plotting backend powered by Plotato.

Enable via::

    import pandas as pd
    pd.options.plotting.backend = "plotato"
    df.plot(kind="line")
"""

from __future__ import annotations

from ._pandas_backend_boxplot import (
    boxplot as boxplot,
)
from ._pandas_backend_boxplot import (
    boxplot_frame as boxplot_frame,
)
from ._pandas_backend_boxplot import (
    boxplot_frame_groupby as boxplot_frame_groupby,
)
from ._pandas_backend_frame import (
    _FALLBACK_CYCLE as _FALLBACK_CYCLE,
)
from ._pandas_backend_frame import (
    _VALID_KINDS as _VALID_KINDS,
)
from ._pandas_backend_frame import (
    _apply_common_formatting as _apply_common_formatting,
)
from ._pandas_backend_frame import (
    _extract_x_values as _extract_x_values,
)
from ._pandas_backend_frame import (
    _is_dataframe as _is_dataframe,
)
from ._pandas_backend_frame import (
    _is_non_numeric_labels as _is_non_numeric_labels,
)
from ._pandas_backend_frame import (
    _plot_single_axes as _plot_single_axes,
)
from ._pandas_backend_frame import (
    _resolve_color_for_col as _resolve_color_for_col,
)
from ._pandas_backend_frame import (
    _resolve_layout as _resolve_layout,
)
from ._pandas_backend_frame import (
    _select_df_columns as _select_df_columns,
)
from ._pandas_backend_plot import (
    hist_frame as hist_frame,
)
from ._pandas_backend_plot import (
    hist_series as hist_series,
)
from ._pandas_backend_plot import (
    plot as plot,
)

__all__ = [
    "plot",
    "hist_series",
    "hist_frame",
    "boxplot",
    "boxplot_frame",
    "boxplot_frame_groupby",
]
