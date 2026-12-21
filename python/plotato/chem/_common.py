"""Internal shared helpers for ``plotato.chem`` modules."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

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


def is_seq_like(obj: Any) -> bool:
    return isinstance(obj, (Sequence, np.ndarray)) and not isinstance(obj, (str, bytes))


def lower_key_map(mapping: Mapping[str, Any]) -> dict[str, Any]:
    return {str(k).strip().lower(): k for k in mapping}


def mapping_get(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def df_to_rows(df: Any) -> list[dict[str, Any]]:
    mod = getattr(type(df), "__module__", "")
    return (
        list(df.to_dicts())
        if mod.startswith("polars") and hasattr(df, "to_dicts")
        else list(df.to_dict(orient="records"))
    )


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
    from_mapping: Callable[[Mapping[str, Any], int], Any],
    from_seq: Callable[[list[Any], int], Any],
    kind: str,
) -> list[Any] | None:
    """Normalize a sequence, single Mapping, or DataFrame of structured specs."""
    if items is None:
        return None
    out: list[Any] = []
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


def coerce_pos(val: Any, name: str, *, unwrap: bool = False) -> float:
    return coerce_float(val, name, min_val=0.0, strict_min=True, unwrap=unwrap)


def coerce_nonneg(val: Any, name: str, *, unwrap: bool = False) -> float:
    return coerce_float(val, name, min_val=0.0, unwrap=unwrap)


def coerce_alpha(val: Any, name: str = "alpha", *, unwrap: bool = False) -> float:
    return coerce_float(val, name, min_val=0.0, max_val=1.0, unwrap=unwrap)


def coerce_equal_1d(
    a: Any, b: Any, name_a: str, name_b: str, *, data: Any = None, **kwargs: Any
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    arr_a = coerce_1d_float64(a, data=data, name=name_a, **kwargs)
    arr_b = coerce_1d_float64(b, data=data, name=name_b, **kwargs)
    if arr_a.size != arr_b.size:
        raise ValueError(
            f"{name_a} and {name_b} must have equal length, got {arr_a.size} and {arr_b.size}"
        )
    return arr_a, arr_b


def maybe_add_legend(
    ax: Any, legend: Any, legend_kw: Mapping[str, Any] | None = None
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
    ax: Any, legend: Any = None, legend_kw: Mapping[str, Any] | None = None
) -> None:
    maybe_add_legend(ax, legend, legend_kw)
    fig = getattr(ax, "_figure", None)
    notify = getattr(fig, "_notify_live_viewer", None) if fig is not None else None
    if callable(notify):
        notify()


def find_axes_spec(spec_doc: dict[str, Any], axes_id: int) -> dict[str, Any] | None:
    """Locate the serialized ``AxesSpec`` dict for ``axes_id`` inside ``spec_doc``."""

    def _walk(node: Any) -> dict[str, Any] | None:
        if not isinstance(node, dict):
            return None
        if node.get("id") == axes_id:
            return node
        children = [node.get("twin_x"), node.get("twin_y")]
        for k in ("extra_twins", "secondary_axes"):
            children.extend(node.get(k) or ())
        for k in ("panels", "insets"):
            children.extend(
                w.get("axes") for w in (node.get(k) or ()) if isinstance(w, dict)
            )
        for child in children:
            if (found := _walk(child)) is not None:
                return found
        return None

    for item in spec_doc.get("axes") or ():
        if (found := _walk(item)) is not None:
            return found
    return None


def mutate_axes_spec(
    ax: Any, axes_id: int, mutator: Callable[[dict[str, Any]], bool]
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
