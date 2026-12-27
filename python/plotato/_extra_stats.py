"""Axis-swapped and statistical plot helpers (step, lollipop, beeswarm, ridgeline, bxp, spy) for :mod:`plotato.extra_plots`."""

from __future__ import annotations

from ._extra_stats_beeswarm import (
    _normalize_feature_groups as _normalize_feature_groups,
)
from ._extra_stats_beeswarm import beeswarm as beeswarm
from ._extra_stats_bxp import bxp as bxp
from ._extra_stats_bxp import matshow as matshow
from ._extra_stats_bxp import spy as spy
from ._extra_stats_ridgeline import ridgeline as ridgeline
from ._extra_stats_ridgeline import ridgelineh as ridgelineh
from ._extra_stats_step import fill_betweenx as fill_betweenx
from ._extra_stats_step import hlines as hlines
from ._extra_stats_step import step as step
from ._extra_stats_step import stepx as stepx
from ._extra_stats_vlines import lollipop as lollipop
from ._extra_stats_vlines import lollipoph as lollipoph
from ._extra_stats_vlines import vlines as vlines
