"""Result TypedDicts and cohort extraction helpers for clinical oncology plots."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, TypedDict, cast
from .._typing import ArrayLike, DataContainer, DataKeyOrArray

import numpy as np
from numpy.typing import NDArray

from ..data import _get_column
from ._common import (
    column_to_list,
    is_pandas_series,
    is_tabular,
    pandas_non_range_index_labels,
    pick_col,
    table_columns,
    to_str_list,
    to_str_opt_list,
    unwrap_container,
)
from ._common import (
    to_float_1d as _common_to_float_1d,
)

RecistCode = Literal["CR", "PR", "SD", "PD"]
RamachandranClass = Literal["favored", "allowed", "outlier"]


class WaterfallResult(TypedDict):
    """Layout and response-rate summary dictionary returned by :func:`waterfall`.

    Attributes
    ----------
    sorted_indices : list of int
        Original patient indices ordered as displayed from left to right.
    cr_count : int
        Number of patients classified as Complete Response (CR).
    pr_count : int
        Number of patients classified as Partial Response (PR).
    sd_count : int
        Number of patients classified as Stable Disease (SD).
    pd_count : int
        Number of patients classified as Progressive Disease (PD).
    orr_pct : float
        Objective response rate percentage ``100 * (CR + PR) / N``.
    dcr_pct : float
        Disease control rate percentage ``100 * (CR + PR + SD) / N``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> changes = np.array([45.0, 24.0, 8.0, -12.0, -35.0, -62.0, -100.0])
    >>> fig, ax = plt.subplots()
    >>> res = plt.bio.waterfall(ax, changes)
    >>> assert res["orr_pct"] > 0.0 and len(res["sorted_indices"]) == 7
    """

    sorted_indices: list[int]
    cr_count: int
    pr_count: int
    sd_count: int
    pd_count: int
    orr_pct: float
    dcr_pct: float


class SwimmerEventDict(TypedDict, total=False):
    """Dictionary representation of a clinical milestone on a swimmer lane.

    Attributes
    ----------
    time : float
        Elapsed time along the patient's lane at which the milestone occurred.
    kind : str
        Event category determining marker shape/color (for example ``'CR'``,
        ``'PR'``, ``'PD'``, ``'response'``, or ``'ae'``).
    label : str or None
        Optional short text label rendered beside the milestone marker.

    Examples
    --------
    >>> import plotato as plt
    >>> events = {"P1": [{"time": 3.5, "kind": "PR", "label": "PR"}], "P2": [{"time": 6.0, "kind": "CR"}]}
    >>> fig, ax = plt.subplots()
    >>> res = plt.bio.swimmer(ax, [14.0, 18.5], patient_ids=["P1", "P2"], events=events)
    >>> assert res["max_end_time"] >= 18.5
    """

    time: float
    kind: str
    label: str | None


class SwimmerPatientDict(TypedDict, total=False):
    """Dictionary representation of a single patient timeline in :func:`swimmer`.

    Attributes
    ----------
    patient_id : str
        Patient display identifier shown on the y-axis.
    id : str
        Fallback alias for ``patient_id``.
    duration : float
        Non-negative total treatment or follow-up duration for the lane bar.
    start_time : float
        Optional timeline start offset (defaults to ``0.0``).
    cohort : str
        Treatment arm or cohort label controlling lane fill color.
    category : str
        Fallback alias for ``cohort``.
    ongoing : bool
        If ``True``, draws a right-pointing arrow indicating ongoing treatment.
    events : sequence of SwimmerEventDict or tuple
        Clinical milestones along this patient's lane as dicts or
        ``(time, kind[, label])`` tuples.

    Examples
    --------
    >>> import plotato as plt
    >>> records = [
    ...     {"patient_id": "PT-01", "duration": 16.0, "cohort": "Arm A", "ongoing": True, "events": [(4.0, "PR")]},
    ...     {"patient_id": "PT-02", "duration": 11.5, "cohort": "Arm B", "ongoing": False, "events": [(8.0, "PD")]},
    ... ]
    >>> fig, ax = plt.subplots()
    >>> res = plt.bio.swimmer(ax, records)
    >>> assert res["ongoing_count"] == 1
    """

    patient_id: str
    id: str
    duration: float
    start_time: float
    cohort: str
    category: str
    ongoing: bool
    events: Sequence[
        SwimmerEventDict | tuple[float, str] | tuple[float, str, str | None]
    ]


class SwimmerResult(TypedDict):
    """Layout summary dictionary returned by :func:`swimmer`.

    Attributes
    ----------
    sorted_indices : list of int
        Original patient indices ordered from bottom lane to top lane.
    cohorts : list of str
        Distinct cohort names in legend display order.
    ongoing_count : int
        Count of patients flagged as still on treatment (``ongoing=True``).
    max_end_time : float
        Maximum ``start_time + duration`` across all valid patient lanes.

    Examples
    --------
    >>> import plotato as plt
    >>> fig, ax = plt.subplots()
    >>> res = plt.bio.swimmer(
    ...     ax,
    ...     [14.2, 9.5, 19.0, 6.8],
    ...     patient_ids=["P1", "P2", "P3", "P4"],
    ...     ongoing=[True, False, True, False],
    ... )
    >>> assert res["ongoing_count"] == 2 and len(res["sorted_indices"]) == 4
    """

    sorted_indices: list[int]
    cohorts: list[str]
    ongoing_count: int
    max_end_time: float


class OncoPrintResult(TypedDict):
    """Ordering and alteration frequency summary returned by :func:`oncoprint`.

    Attributes
    ----------
    gene_order : list of int
        Original gene row indices in top-to-bottom display order.
    sample_order : list of int
        Original sample column indices in left-to-right memo-sorted order.
    gene_frequencies : list of float
        Fraction of altered samples in ``[0, 1]`` for each gene in display order.
    altered_sample_fraction : float
        Fraction of samples harboring at least one alteration across all genes.

    Examples
    --------
    >>> import plotato as plt
    >>> mat = {
    ...     "TP53": ["missense", "truncating", None, "missense", None],
    ...     "KRAS": ["missense", None, "amp", None, "missense"],
    ...     "CDKN2A": ["homdel", "homdel", None, None, None],
    ... }
    >>> fig, ax = plt.subplots()
    >>> res = plt.bio.oncoprint(ax, mat)
    >>> assert len(res["gene_order"]) == 3 and 0.0 <= res["altered_sample_fraction"] <= 1.0
    """

    gene_order: list[int]
    sample_order: list[int]
    gene_frequencies: list[float]
    altered_sample_fraction: float


class RamachandranResult(TypedDict):
    """Region-classification summary returned by :func:`ramachandran`.

    Attributes
    ----------
    favored_count : int
        Number of finite residues falling inside favored conformational basins.
    allowed_count : int
        Number of finite residues falling inside additionally allowed regions.
    outlier_count : int
        Number of finite residues falling outside allowed conformational regions.
    total_valid : int
        Total count of finite ``(phi, psi)`` residue angle pairs evaluated.
    favored_pct : float
        Percentage of valid residues in favored regions.
    allowed_pct : float
        Percentage of valid residues in allowed regions.
    outlier_pct : float
        Percentage of valid residues classified as conformational outliers.
    classifications : list of ('favored', 'allowed', 'outlier', or None)
        Per-residue classification aligned with input ``phi``/``psi`` order
        (``None`` for non-finite entries).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> phi = np.array([-62.0, -64.0, -125.0, -132.0, 58.0, 120.0])
    >>> psi = np.array([-42.0, -40.0, 132.0, 138.0, 42.0, -140.0])
    >>> fig, ax = plt.subplots()
    >>> res = plt.bio.ramachandran(ax, phi, psi)
    >>> assert res["total_valid"] == 6 and res["favored_count"] >= 4
    """

    favored_count: int
    allowed_count: int
    outlier_count: int
    total_valid: int
    favored_pct: float
    allowed_pct: float
    outlier_pct: float
    classifications: list[RamachandranClass | None]


_WATERFALL_CHANGE_COLS = (
    "change_pct",
    "changes",
    "change",
    "best_change",
    "pct_change",
    "tumor_change",
    "value",
)
_PATIENT_ID_COLS = (
    "patient_id",
    "patient",
    "subject_id",
    "subject",
    "sample_id",
    "sample",
    "id",
)
_WATERFALL_CAT_COLS = ("category", "categories", "response", "responses", "recist")
_SWIMMER_DURATION_COLS = ("duration", "durations", "time", "followup", "follow_up")
_SWIMMER_START_COLS = ("start_time", "start", "t0")
_SWIMMER_COHORT_COLS = ("category", "categories", "cohort", "arm", "group", "treatment")
_SWIMMER_ONGOING_COLS = ("ongoing", "on_treatment", "active", "continuing")
_EVENT_TIME_COLS = ("time", "event_time", "t", "day", "month")
_EVENT_KIND_COLS = ("kind", "event", "type", "event_type", "milestone")
_EVENT_LABEL_COLS = ("label", "text", "note")
_ONCOPRINT_GENE_COLS = ("gene", "genes", "gene_name", "hugo_symbol", "symbol")
_RAMA_PHI_COLS = ("phi", "phi_deg")
_RAMA_PSI_COLS = ("psi", "psi_deg")
_RAMA_LABEL_COLS = ("label", "residue", "resname", "id", "name")

# Offset slightly from dense canonical scatter centroids (-120, 130), (-63, -43), (60, 40)
# so basin letters remain unobstructed inside/beside each favored structural basin.
_RAMA_BASIN_LABELS: tuple[tuple[str, float, float], ...] = (
    (r"$\beta$", -146.0, 158.0),
    (r"$\alpha_R$", -104.0, -12.0),
    (r"$\alpha_L$", 60.0, 74.0),
)


def _to_float_1d(
    values: DataKeyOrArray | None,
    *,
    data: ArrayLike | DataContainer | None = None,
    name: str = "values",
) -> NDArray[np.float64]:
    return _common_to_float_1d(values, data=data, name=name, blank_str_as_nan=True)


def _table_column_values(table: object, col_name: str) -> list[Any]:
    return column_to_list(
        _get_column(unwrap_container(table, unwrap_pint=False), col_name)
    )


def _extract_clinical_cohort(
    primary: Any,
    *,
    data: ArrayLike | DataContainer | None,
    patient_ids: Any,
    categories: Any,
    primary_name: str,
    primary_cols: tuple[str, ...],
    cat_cols: tuple[str, ...],
    missing_col_hint: str,
    default_cats_none: bool = False,
) -> tuple[
    NDArray[np.float64], list[str], list[str | None] | None, Any, list[str] | None
]:
    """Resolve tabular, mapping, or vector ``(values, patient_ids, categories)`` inputs."""
    unwrapped = unwrap_container(primary, unwrap_pint=False)
    resolved_cats: list[str | None] | None = None

    if data is None and is_tabular(unwrapped):
        cols = table_columns(unwrapped)
        p_col = pick_col(cols, primary_cols)
        if p_col is None:
            raise ValueError(
                f"Could not infer {missing_col_hint} column from table columns {cols!r}; "
                f"pass data=df and {primary_name}='<column_name>'"
            )
        primary_arr = _to_float_1d(p_col, data=unwrapped, name=primary_name)
        n = int(primary_arr.size)
        if patient_ids is None:
            id_col = pick_col(cols, _PATIENT_ID_COLS)
            if id_col is not None:
                resolved_ids = to_str_list(id_col, data=unwrapped, prefix="P")
            else:
                resolved_ids = pandas_non_range_index_labels(unwrapped) or [
                    f"P{i + 1}" for i in range(n)
                ]
        else:
            resolved_ids = to_str_list(patient_ids, data=unwrapped, prefix="P")

        if categories is None:
            cat_col = pick_col(cols, cat_cols)
            if cat_col is not None:
                resolved_cats = to_str_opt_list(cat_col, data=unwrapped)
            elif not default_cats_none:
                resolved_cats = [cast("str | None", None)] * n
        else:
            resolved_cats = to_str_opt_list(categories, data=unwrapped)
        return primary_arr, resolved_ids, resolved_cats, unwrapped, cols

    if data is None and isinstance(unwrapped, Mapping):
        primary_arr = _to_float_1d(list(unwrapped.values()), name=primary_name)
        n = int(primary_arr.size)
        resolved_ids = (
            [str(k) for k in unwrapped]
            if patient_ids is None
            else to_str_list(patient_ids, prefix="P")
        )
        if categories is not None:
            resolved_cats = to_str_opt_list(categories)
        elif not default_cats_none:
            resolved_cats = [cast("str | None", None)] * n
        return primary_arr, resolved_ids, resolved_cats, None, None

    primary_arr = _to_float_1d(unwrapped, data=data, name=primary_name)
    n = int(primary_arr.size)
    if patient_ids is not None:
        resolved_ids = to_str_list(patient_ids, data=data, prefix="P")
    elif data is None and is_pandas_series(unwrapped):
        resolved_ids = pandas_non_range_index_labels(unwrapped) or [
            f"P{i + 1}" for i in range(n)
        ]
    else:
        resolved_ids = [f"P{i + 1}" for i in range(n)]
    if categories is not None:
        resolved_cats = to_str_opt_list(categories, data=data)
    elif not default_cats_none:
        resolved_cats = [cast("str | None", None)] * n
    return primary_arr, resolved_ids, resolved_cats, None, None
