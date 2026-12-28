"""Internal shared helpers for ``plotato.chem`` modules."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, TYPE_CHECKING, TypeVar, cast
from .._typing import ArrayLike, DataContainer, GuidePlacement

if TYPE_CHECKING:
    from .._typing_protocols import _AxesMixinHost
    from ..axes import Axes

_T = TypeVar("_T")

import numpy as np
import numpy.typing as npt

from ..sci_proj._common import (
    TupleResultMixin,
    coerce_1d_float64,
    coerce_nonneg_int,
    coerce_single_color_str,
    is_missing_scalar,
    normalize_color_str,
    raw_to_numpy_array,
    unwrap_axes,
    unwrap_container,
    unwrap_raw,
)

# Re-exported for chem submodules.
_REEXPORTS = (
    TupleResultMixin,
    coerce_1d_float64,
    coerce_nonneg_int,
    coerce_single_color_str,
    is_missing_scalar,
    normalize_color_str,
    raw_to_numpy_array,
    unwrap_axes,
    unwrap_container,
    unwrap_raw,
)


def is_seq_like(obj: object) -> bool:
    return isinstance(obj, (Sequence, np.ndarray)) and not isinstance(obj, (str, bytes))


def lower_key_map(mapping: Mapping[str, object]) -> dict[str, str]:
    return {str(k).strip().lower(): str(k) for k in mapping}


def mapping_get(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def df_to_rows(df: DataContainer) -> list[dict[str, Any]]:
    mod = getattr(type(df), "__module__", "")
    to_dicts = getattr(df, "to_dicts", None)
    if mod.startswith("polars") and callable(to_dicts):
        return list(cast(Any, to_dicts()))
    to_dict = getattr(df, "to_dict", None)
    if callable(to_dict):
        return list(cast(Any, to_dict(orient="records")))
    raise TypeError(f"Expected DataFrame-like object, got {type(df).__name__}")


def iter_records(obj: Any) -> Iterable[Any]:
    mod = getattr(type(obj), "__module__", "")
    if mod.startswith("pandas") and hasattr(obj, "to_dict") and hasattr(obj, "columns"):
        return obj.to_dict(orient="records")
    if mod.startswith("polars") and hasattr(obj, "to_dicts"):
        return obj.to_dicts()
    return (obj,) if isinstance(obj, Mapping) else obj


def parse_structured(
    items: Any,
    *,
    from_mapping: Callable[[Mapping[str, Any], int], _T],
    from_seq: Callable[[list[Any], int], _T],
    kind: str,
) -> list[_T] | None:
    """Normalize a sequence, single Mapping, or DataFrame of structured specs."""
    if items is None:
        return None
    out: list[_T] = []
    for idx, item in enumerate(iter_records(items)):
        if isinstance(item, Mapping):
            out.append(from_mapping(item, idx))
        elif is_seq_like(item):
            out.append(from_seq(list(item), idx))
        else:
            raise TypeError(f"Invalid {kind} specification at index {idx}: {item!r}")
    return out


def coerce_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
    unwrap: bool = False,
) -> float:
    """Validate and convert a scalar into a finite Python ``float`` with optional bounds."""
    if unwrap:
        val = unwrap_container(val, unwrap_pint=True)
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a finite real number, got bool ({val!r})")
    if isinstance(val, np.ndarray):
        if val.size != 1:
            raise ValueError(f"{name} must be a scalar, got array of shape {val.shape}")
        val = val.item()
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number, got {val!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None and (out <= min_val if strict_min else out < min_val):
        raise ValueError(
            f"{name} must be {'>' if strict_min else '>='} {min_val}, got {val!r}"
        )
    if max_val is not None and (out >= max_val if strict_max else out > max_val):
        raise ValueError(
            f"{name} must be {'<' if strict_max else '<='} {max_val}, got {val!r}"
        )
    return out


def coerce_pos(val: object, name: str, *, unwrap: bool = False) -> float:
    return coerce_float(val, name, min_val=0.0, strict_min=True, unwrap=unwrap)


def coerce_nonneg(val: object, name: str, *, unwrap: bool = False) -> float:
    return coerce_float(val, name, min_val=0.0, unwrap=unwrap)


def coerce_alpha(val: object, name: str = "alpha", *, unwrap: bool = False) -> float:
    return coerce_float(val, name, min_val=0.0, max_val=1.0, unwrap=unwrap)


def coerce_equal_1d(
    a: ArrayLike,
    b: ArrayLike,
    name_a: str,
    name_b: str,
    *,
    data: ArrayLike | DataContainer | None = None,
    **kwargs: Any,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    arr_a = coerce_1d_float64(a, data=data, name=name_a, **kwargs)
    arr_b = coerce_1d_float64(b, data=data, name=name_b, **kwargs)
    if arr_a.size != arr_b.size:
        raise ValueError(
            f"{name_a} and {name_b} must have equal length, got {arr_a.size} and {arr_b.size}"
        )
    return arr_a, arr_b


def maybe_add_legend(
    ax: Axes | _AxesMixinHost,
    legend: GuidePlacement | None,
    legend_kw: Mapping[str, Any] | None = None,
) -> None:
    if legend is None or legend is False:
        return
    maybe_guides = getattr(ax, "_maybe_add_guides", None)
    kw = dict(legend_kw) if legend_kw is not None else None
    if callable(maybe_guides):
        maybe_guides(None, legend=legend, legend_kw=kw)
    else:
        leg_kw = kw or {}
        if isinstance(legend, str):
            leg_kw.setdefault("loc", legend)
        ax.legend(**leg_kw)


def finish_axes_plot(
    ax: Axes,
    legend: GuidePlacement | None = None,
    legend_kw: Mapping[str, object] | None = None,
) -> None:
    maybe_add_legend(ax, legend, legend_kw)
    fig = getattr(ax, "_figure", None)
    notify = getattr(fig, "_notify_live_viewer", None) if fig is not None else None
    if callable(notify):
        notify()


from .._spec_tree import find_axes_spec


def mutate_axes_spec(
    ax: Axes | _AxesMixinHost,
    axes_id: int,
    mutator: Callable[[dict[str, Any]], bool],
) -> bool:
    """Apply an in-place JSON spec mutation to ``ax`` and rebind ``FigureHandle`` if modified."""
    fig, handle = getattr(ax, "_figure", None), getattr(ax, "_handle", None)
    if fig is None or handle is None or not hasattr(fig, "_rebind_handle"):
        return False
    spec_doc = json.loads(handle.to_json())
    ax_spec = find_axes_spec(spec_doc, axes_id)
    if ax_spec is None or not mutator(ax_spec):
        return False
    from ..figure import _roundtrip_spec_doc

    fig._rebind_handle(_roundtrip_spec_doc(spec_doc))
    return True
