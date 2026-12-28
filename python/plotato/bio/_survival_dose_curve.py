"""4PL Hill dose-response curve parsing and plotting helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast
from .._typing import DataContainer, DataKeyOrArray

import numpy as np

from .._bridge import axes_bridge
from ..axes import Axes
from ..data import _get_column, _to_numpy_1d, is_sequence_of_sequences
from ._common import create_figure_axes, is_axes
from ._survival_dose_km import _apply_pre_format
from ._survival_dose_types import (
    DoseResponseResult,
    HillFitResult,
    _coerce_color_str,
    _coerce_float_1d,
    _is_tabular,
    _ordered_group_indices,
    _resolve_label_override,
    _resolve_per_group_mapping,
)


def _make_dose_curve_dict(
    lbl: str,
    d_arr: np.ndarray,
    r_arr: np.ndarray,
    col_val: Any,
    mrk_val: Any,
) -> dict[str, object]:
    return {
        "label": lbl,
        "doses": np.ascontiguousarray(d_arr, dtype=np.float64),
        "responses": np.ascontiguousarray(r_arr, dtype=np.float64),
        "color": _coerce_color_str(col_val),
        "marker": str(mrk_val) if mrk_val is not None else None,
    }


def _parse_dose_curves_container(
    curves: object,
    *,
    labels: str | Sequence[str] | Mapping[object, str] | None = None,
    colors: str | Sequence[object] | Mapping[object, object] | None = None,
    markers: str | Sequence[str] | Mapping[object, str] | None = None,
) -> list[dict[str, object]]:
    items: list[tuple[object, str, object, object, object, object]] = []
    if isinstance(curves, Mapping):
        for k, v in curves.items():
            if isinstance(v, Mapping):
                d = v["doses"] if "doses" in v else v.get("dose")
                r = v["responses"] if "responses" in v else v.get("response")
                items.append(
                    (k, str(v.get("label", k)), d, r, v.get("color"), v.get("marker"))
                )
            elif (
                isinstance(v, Sequence)
                and not isinstance(v, (str, bytes))
                and len(v) in (2, 3, 4)
            ):
                items.append(
                    (
                        k,
                        str(k),
                        v[0],
                        v[1],
                        v[2] if len(v) >= 3 else None,
                        v[3] if len(v) == 4 else None,
                    )
                )
            else:
                raise ValueError(f"invalid dose curve mapping entry at {k!r}")
    elif isinstance(curves, Sequence) and not isinstance(curves, (str, bytes)):
        for idx, entry in enumerate(curves):
            if isinstance(entry, Mapping):
                lbl = str(entry.get("label") or f"Compound {idx + 1}")
                d = entry["doses"] if "doses" in entry else entry.get("dose")
                r = (
                    entry["responses"]
                    if "responses" in entry
                    else entry.get("response")
                )
                items.append((lbl, lbl, d, r, entry.get("color"), entry.get("marker")))
            elif (
                isinstance(entry, Sequence)
                and not isinstance(entry, (str, bytes))
                and 3 <= len(entry) <= 5
            ):
                lbl = str(entry[0])
                items.append(
                    (
                        lbl,
                        lbl,
                        entry[1],
                        entry[2],
                        entry[3] if len(entry) >= 4 else None,
                        entry[4] if len(entry) == 5 else None,
                    )
                )
            else:
                raise ValueError(f"invalid dose curve entry at index {idx}")
    else:
        raise TypeError("curves must be a sequence or mapping")

    if not items:
        raise ValueError("dose_response() requires at least one dose-response curve")

    n_curves = len(items)
    parsed: list[dict[str, object]] = []
    for idx, (raw_key, base_lbl, d_raw, r_raw, e_col, e_mrk) in enumerate(items):
        lbl = _resolve_label_override(labels, idx, raw_key, base_lbl)
        d_arr = _coerce_float_1d(d_raw, "doses")
        r_arr = _coerce_float_1d(r_raw, "responses")
        if d_arr.size != r_arr.size:
            raise ValueError(
                f"doses length ({d_arr.size}) does not match responses length ({r_arr.size})"
                + (f" for {lbl!r}" if lbl else "")
            )
        parsed.append(
            _make_dose_curve_dict(
                lbl,
                d_arr,
                r_arr,
                e_col
                if e_col is not None
                else _resolve_per_group_mapping(colors, idx, raw_key, lbl, n_curves),
                e_mrk
                if e_mrk is not None
                else _resolve_per_group_mapping(markers, idx, raw_key, lbl, n_curves),
            )
        )
    return parsed


def _is_dose_curve_sequence(obj: object) -> bool:
    if isinstance(obj, (str, bytes, Mapping)) or _is_tabular(obj):
        return False
    if not isinstance(obj, Sequence) or not obj:
        return False
    first = obj[0]
    if isinstance(first, Mapping):
        return ("doses" in first or "dose" in first) and (
            "responses" in first or "response" in first
        )
    return (
        isinstance(first, Sequence)
        and not isinstance(first, (str, bytes))
        and 3 <= len(first) <= 5
        and isinstance(first[0], str)
    )


def _assemble_multi_dose_curves(
    d_list: Sequence[object],
    r_list: Sequence[object],
    *,
    labels: str | Sequence[str] | Mapping[object, str] | None = None,
    colors: str | Sequence[object] | Mapping[object, object] | None = None,
    markers: str | Sequence[str] | Mapping[object, str] | None = None,
) -> list[dict[str, object]]:
    n_curves = len(d_list)
    if n_curves == 0:
        raise ValueError("dose_response() requires at least one dose-response curve")
    parsed: list[dict[str, object]] = []
    for idx, (d_item, r_item) in enumerate(zip(d_list, r_list)):
        lbl = _resolve_label_override(
            labels, idx, idx, f"Compound {idx + 1}" if n_curves > 1 else ""
        )
        d_arr = _coerce_float_1d(d_item, "doses")
        r_arr = _coerce_float_1d(r_item, "responses")
        if d_arr.size != r_arr.size:
            raise ValueError(
                f"doses length ({d_arr.size}) does not match responses length ({r_arr.size}) "
                f"at curve index {idx}"
            )
        parsed.append(
            _make_dose_curve_dict(
                lbl,
                d_arr,
                r_arr,
                _resolve_per_group_mapping(colors, idx, idx, lbl, n_curves),
                _resolve_per_group_mapping(markers, idx, idx, lbl, n_curves),
            )
        )
    return parsed


def _build_dose_curves_from_vectors(
    d_raw: object,
    r_raw: object,
    g_raw: object = None,
    *,
    labels: str | Sequence[str] | Mapping[object, str] | None = None,
    colors: str | Sequence[object] | Mapping[object, object] | None = None,
    markers: str | Sequence[str] | Mapping[object, str] | None = None,
) -> list[dict[str, object]]:
    d_arr = _coerce_float_1d(d_raw, "doses")
    r_arr = _coerce_float_1d(r_raw, "responses")
    if d_arr.size != r_arr.size:
        raise ValueError(
            f"doses length ({d_arr.size}) does not match responses length ({r_arr.size})"
        )
    if d_arr.size == 0:
        raise ValueError("dose_response() requires non-empty doses and responses")

    if g_raw is None:
        lbl = _resolve_label_override(labels, 0, 0, "")
        return [
            _make_dose_curve_dict(
                lbl,
                d_arr,
                r_arr,
                _resolve_per_group_mapping(colors, 0, 0, lbl, 1),
                _resolve_per_group_mapping(markers, 0, 0, lbl, 1),
            )
        ]

    g_buckets = _ordered_group_indices(g_raw)
    g_len = _to_numpy_1d(g_raw).size
    if g_len != d_arr.size:
        raise ValueError(
            f"group length ({g_len}) does not match doses length ({d_arr.size})"
        )
    if not g_buckets:
        raise ValueError("group column contains no non-missing group labels")

    n_curves = len(g_buckets)
    return [
        _make_dose_curve_dict(
            (lbl := _resolve_label_override(labels, idx, raw_key, str(raw_key))),
            d_arr[idxs],
            r_arr[idxs],
            _resolve_per_group_mapping(colors, idx, raw_key, lbl, n_curves),
            _resolve_per_group_mapping(markers, idx, raw_key, lbl, n_curves),
        )
        for idx, (raw_key, idxs) in enumerate(g_buckets)
    ]


def _extract_dose_curves(
    doses: DataKeyOrArray,
    responses: DataKeyOrArray,
    *,
    data: DataContainer | None = None,
    group: object = None,
    curves: object = None,
    labels: str | Sequence[str] | Mapping[object, str] | None = None,
    colors: str | Sequence[object] | Mapping[object, object] | None = None,
    markers: str | Sequence[str] | Mapping[object, str] | None = None,
) -> list[dict[str, Any]]:
    if curves is not None:
        return _parse_dose_curves_container(
            curves, labels=labels, colors=colors, markers=markers
        )
    if responses is None and (
        _is_dose_curve_sequence(doses) or isinstance(doses, Mapping)
    ):
        return _parse_dose_curves_container(
            doses, labels=labels, colors=colors, markers=markers
        )
    if data is not None:
        if doses is None or responses is None:
            raise ValueError(
                "dose_response() requires `doses` and `responses` when `data` is given"
            )
        return _build_dose_curves_from_vectors(
            _get_column(data, doses) if isinstance(doses, str) else doses,
            _get_column(data, responses) if isinstance(responses, str) else responses,
            _get_column(data, group) if isinstance(group, str) else group,
            labels=labels,
            colors=colors,
            markers=markers,
        )
    if _is_tabular(doses):
        raise ValueError(
            "when passing a DataFrame to dose_response(), pass column names via "
            "`dose_response(ax, doses='dose_col', responses='resp_col', data=df, group='group_col')`"
        )
    if doses is None or responses is None:
        raise ValueError("dose_response() requires both `doses` and `responses`")
    if group is not None:
        return _build_dose_curves_from_vectors(
            doses, responses, group, labels=labels, colors=colors, markers=markers
        )

    if is_sequence_of_sequences(doses) and is_sequence_of_sequences(responses):
        d_list, r_list = list(doses), list(responses)
        if len(d_list) != len(r_list):
            raise ValueError(
                f"number of dose arrays ({len(d_list)}) != number of response arrays ({len(r_list)})"
            )
        return _assemble_multi_dose_curves(
            d_list, r_list, labels=labels, colors=colors, markers=markers
        )

    d_arr = _coerce_float_1d(doses, "doses")
    if is_sequence_of_sequences(responses):
        if isinstance(responses, np.ndarray) and responses.ndim == 2:
            r_mat = np.asarray(responses, dtype=np.float64)
            n_d = int(d_arr.size)
            n_lbls = (
                len(labels)
                if isinstance(labels, Sequence) and not isinstance(labels, str)
                else None
            )
            if r_mat.shape[1] == n_d and (
                r_mat.shape[0] != n_d or n_lbls != r_mat.shape[1]
            ):
                r_list = [r_mat[i, :] for i in range(r_mat.shape[0])]
            elif r_mat.shape[0] == n_d:
                r_list = [r_mat[:, i] for i in range(r_mat.shape[1])]
            else:
                raise ValueError(
                    f"2D responses shape {r_mat.shape} is incompatible with doses length {n_d}"
                )
        else:
            r_list = list(responses)
        return _assemble_multi_dose_curves(
            [d_arr] * len(r_list), r_list, labels=labels, colors=colors, markers=markers
        )

    return _build_dose_curves_from_vectors(
        d_arr, responses, None, labels=labels, colors=colors, markers=markers
    )


def dose_response(
    ax: Axes | Any,
    doses: DataKeyOrArray | None = None,
    responses: DataKeyOrArray | None = None,
    *,
    labels: str | Sequence[str] | Mapping[Any, str] | None = None,
    show_ic50: bool = True,
    show_ic50_lines: bool | None = None,
    show_ic50_badge: bool | None = None,
    dose_unit: str | None = None,
    data: DataContainer | None = None,
    group: Any = None,
    hue: DataKeyOrArray | None = None,
    by: DataKeyOrArray | None = None,
    curves: Any = None,
    colors: str | Sequence[object] | Mapping[Any, Any] | None = None,
    markers: str | Sequence[str] | Mapping[Any, str] | None = None,
    replicates: bool = True,
    show_replicates: bool | None = None,
    errorbars: bool = True,
    show_errorbars: bool | None = None,
    error_type: Literal["sd", "sem"] = "sd",
    use_sem: bool | None = None,
    curve_points: int = 200,
    linewidth: float = 2.0,
    replicate_size: float = 18.0,
    mean_marker_size: float = 5.0,
    capsize: float = 3.0,
    fontsize: float = 8.0,
    zorder: int | None = None,
    legend: bool | str | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float | None, float | None] | None = None,
    figsize: tuple[Any, Any] | None = None,
    refwidth: float | str | None = None,
    refaspect: float | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    backend: str | None = None,
    journal: str | None = None,
) -> DoseResponseResult:
    r"""Plot 4-parameter logistic (Hill) dose-response curves on a log10 concentration axis.

    Fits a 4PL Hill curve to each compound/series in pure Rust, renders the smooth
    fitted curve, optional replicate points and SD/SEM error bars, and optional
    IC50/EC50 drop-lines and summary badges.

    Parameters
    ----------
    ax : Axes or array-like
        Target :class:`Axes` to plot onto. If a non-``Axes`` value is passed, it
        is interpreted as ``doses`` (shifting ``doses`` to ``responses``) and a
        new figure and axes are created automatically.
    doses : array-like of float, sequence of array-likes, Mapping, str, or None, optional
        Strictly positive concentrations: a 1D array, a list of per-curve dose
        arrays, a column name in ``data``, or a curve mapping/sequence when
        ``responses`` is ``None``.
    responses : array-like of float, 2D ndarray, sequence of array-likes, str, or None, optional
        Measured responses aligned with ``doses``: a 1D array, a 2D array with
        one row or column per curve, a list of per-curve response arrays, or a
        column name in ``data``.
    labels : str, sequence of str, or Mapping, optional
        Compound or curve labels applied by index or group key.
    show_ic50 : bool, default True
        Master toggle enabling both IC50 drop-lines and IC50 value badges unless
        individually overridden by ``show_ic50_lines`` or ``show_ic50_badge``.
    show_ic50_lines : bool, optional
        Explicitly enable or disable dashed horizontal/vertical drop-lines at each
        fitted IC50. Defaults to ``show_ic50``.
    show_ic50_badge : bool, optional
        Explicitly enable or disable the text badge reporting fitted IC50 values.
        Defaults to ``show_ic50``.
    dose_unit : str, optional
        Concentration unit suffix displayed on the IC50 badge and default x-axis
        label (for example ``'nM'`` or ``'uM'``).
    data : pandas.DataFrame, polars.DataFrame, Mapping, or None, optional
        Optional tabular container used to look up string column names passed to
        ``doses``, ``responses``, and ``group``.
    group : array-like, str, or None, optional
        Compound/condition vector or column name in ``data`` splitting rows into
        multiple dose-response curves.
    hue : array-like, str, or None, optional
        Alias for ``group`` (seaborn-style naming).
    by : array-like, str, or None, optional
        Alias for ``group`` (pandas-style naming).
    curves : Mapping or sequence of curve specs, or None, optional
        Explicit multi-curve container as ``{name: (doses, responses[, color[, marker]])}``,
        dicts with ``doses``/``responses`` keys, or ``(label, doses, responses)`` tuples.
    colors : color-like, sequence of color-like, or Mapping, optional
        Per-curve color overrides globally, by index, or by label.
    markers : str, sequence of str, or Mapping, optional
        Per-curve marker shapes (for example ``'o'``, ``'s'``, ``'^'``).
    replicates : bool, default True
        Whether to overlay individual replicate observations at each concentration.
    show_replicates : bool, optional
        Explicit override for ``replicates``.
    errorbars : bool, default True
        Whether to draw mean +/- error bars across replicates at each concentration.
    show_errorbars : bool, optional
        Explicit override for ``errorbars``.
    error_type : {'sd', 'sem'}, default 'sd'
        Dispersion metric for replicate error bars: standard deviation (``'sd'``)
        or standard error of the mean (``'sem'``).
    use_sem : bool, optional
        Explicit boolean override selecting SEM (``True``) over SD (``False``).
    curve_points : int, default 200
        Number of log-spaced evaluation points used to render each smooth 4PL curve.
    linewidth : float, default 2.0
        Stroke width in points for fitted Hill curves.
    replicate_size : float, default 18.0
        Marker area in square points for individual replicate scatter points.
    mean_marker_size : float, default 5.0
        Marker radius/size in points for per-concentration mean markers.
    capsize : float, default 3.0
        Half-width in points of horizontal caps on replicate error bars.
    fontsize : float, default 8.0
        Font size in points for IC50 annotations.
    zorder : int, optional
        Drawing layer order for the dose-response series.
    legend : bool or str, optional
        Whether to show a legend, or a Plotato location string (for example ``'ur'``).
    title : str, optional
        Axes title applied after plotting.
    xlabel : str, optional
        Concentration x-axis label override.
    ylabel : str, optional
        Response y-axis label override.
    xlim : tuple of (float or None, float or None), optional
        Explicit horizontal concentration limits ``(xmin, xmax)``.
    ylim : tuple of (float or None, float or None), optional
        Explicit vertical response limits ``(ymin, ymax)``.
    figsize : tuple of (float or str, float or str), optional
        Figure dimensions when creating a standalone figure.
    refwidth : float or str, optional
        Reference panel width forwarded to standalone figure creation.
    refaspect : float, optional
        Reference panel aspect ratio forwarded to standalone figure creation.
    dpi : float, optional
        Figure resolution in dots per inch for raster exports.
    theme : str, optional
        Named Plotato theme applied to a newly created figure.
    backend : str, optional
        Plotato rendering backend override (for example ``'cpu'``).
    journal : str, optional
        Journal style preset forwarded to standalone figure creation.

    Returns
    -------
    DoseResponseResult
        Sequence-like result exposing ``fig``, ``ax``, ``fits`` (list of
        :class:`HillFitResult`), ``ic50``, and ``ic50s``.

    Raises
    ------
    ValueError
        If ``doses``/``responses`` lengths disagree, ``error_type`` is invalid,
        or curve inputs are missing.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(17)
    >>> conc = np.repeat(np.geomspace(1e-3, 1e2, 8), 3)
    >>> resp_a = 6.0 + 94.0 / (1.0 + (conc / 0.18) ** 1.3) + rng.normal(0.0, 2.5, conc.size)
    >>> resp_b = 8.0 + 92.0 / (1.0 + (conc / 2.40) ** 1.1) + rng.normal(0.0, 2.5, conc.size)
    >>> fig, ax = plt.subplots(figsize=(5.6, 3.8))
    >>> res = plt.bio.dose_response(
    ...     ax,
    ...     curves={"Lead Compound": (conc, resp_a), "Analog B": (conc, resp_b)},
    ...     dose_unit="uM",
    ...     error_type="sem",
    ...     legend="ur",
    ...     title="Kinase Inhibition Assay (4PL Fit)",
    ...     xlabel=r"Inhibitor concentration ($c$, $\mu$M)",
    ...     ylabel="Relative viability (%)",
    ... )
    >>> fig.save("dose_response_4pl.svg")
    """
    if is_axes(ax):
        target_ax, fig, created_figure = ax, ax._figure, False
    else:
        if ax is not None:
            if responses is not None:
                raise TypeError(
                    "dose_response(ax, doses, responses, ...) expected an Axes as its first argument"
                )
            responses, doses = doses, cast("DataKeyOrArray | None", ax)
        fig, target_ax = create_figure_axes(
            figsize=figsize,
            refwidth=refwidth,
            refaspect=refaspect,
            dpi=dpi,
            theme=theme,
            backend=backend,
            journal=journal,
        )
        created_figure = True

    eff_group = group if group is not None else (hue if hue is not None else by)
    parsed_curves = _extract_dose_curves(
        cast("DataKeyOrArray", doses),
        cast("DataKeyOrArray", responses),
        data=data,
        group=eff_group,
        curves=curves,
        labels=labels,
        colors=colors,
        markers=markers,
    )

    if use_sem is not None:
        eff_sem = bool(use_sem)
    else:
        err_kind = str(error_type).strip().lower()
        if err_kind not in ("sd", "sem"):
            raise ValueError(f"error_type must be 'sd' or 'sem', got {error_type!r}")
        eff_sem = err_kind == "sem"

    _apply_pre_format(
        target_ax, xlim=xlim, ylim=ylim, title=title, xlabel=xlabel, ylabel=ylabel
    )

    raw_fits = axes_bridge(target_ax).call_axes(
        "add_dose_response",
        parsed_curves,
        curve_points=int(curve_points),
        show_replicates=bool(replicates)
        if show_replicates is None
        else bool(show_replicates),
        show_errorbars=bool(errorbars)
        if show_errorbars is None
        else bool(show_errorbars),
        use_sem=eff_sem,
        show_ic50_lines=bool(show_ic50)
        if show_ic50_lines is None
        else bool(show_ic50_lines),
        show_ic50_badge=bool(show_ic50)
        if show_ic50_badge is None
        else bool(show_ic50_badge),
        dose_unit=dose_unit,
        linewidth=float(linewidth),
        replicate_size=float(replicate_size),
        mean_marker_size=float(mean_marker_size),
        capsize=float(capsize),
        fontsize=float(fontsize),
        zorder=zorder,
    )

    fits = [
        HillFitResult(
            label=curve["label"],
            bottom=float(fit["bottom"]),
            top=float(fit["top"]),
            ic50=float(fit["ic50"]),
            hill_slope=float(fit["hill_slope"]),
            r_squared=float(fit["r_squared"]),
            color=curve["color"],
            marker=curve["marker"],
        )
        for curve, fit in zip(parsed_curves, raw_fits)
    ]

    has_labels = any(bool(c["label"].strip()) for c in parsed_curves)
    auto_legend = created_figure and has_labels and len(parsed_curves) >= 2
    if (auto_legend if legend is None else bool(legend)) and has_labels:
        target_ax.legend(loc=legend if isinstance(legend, str) else "ur")

    assert fig is not None
    return DoseResponseResult(fig=fig, ax=target_ax, fits=fits)
