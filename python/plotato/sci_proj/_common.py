"""Internal shared helpers for ``plotato.sci_proj``, ``plotato.chem``, and ``plotato.bio``."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt

from ..axes import _coerce_single_color
from ..colors import (
    _CUSTOM_COLORS,
    Colormap,
    parse_color_rgba,
    resolve_cmap_name,
    rgba_to_hex,
    to_hex,
)
from ..data import _get_column, _is_narwhals_object, _is_pint_quantity
from ..rc import rc


def resolve_axes_handle(
    ax: Any,
    *,
    allow_1x1_grid: bool = False,
    required_method: str | None = None,
) -> tuple[Any, Any, int]:
    """Validate and extract ``(target_ax, handle, axes_id)`` from a Plotato ``Axes``."""
    target = ax
    if allow_1x1_grid and hasattr(target, "_axes") and not hasattr(target, "_handle"):
        axes_list = getattr(target, "_axes", None)
        if isinstance(axes_list, Sequence) and len(axes_list) == 1:
            target = axes_list[0]
        else:
            count = len(axes_list) if isinstance(axes_list, Sequence) else 0
            raise ValueError(
                f"Expected a single Plotato Axes instance, got AxesGrid with {count} axes"
            )

    handle = getattr(target, "_handle", None)
    axes_id = getattr(target, "_id", None)
    if (
        handle is None
        or axes_id is None
        or (required_method is not None and not hasattr(handle, required_method))
    ):
        method_hint = f".{required_method}" if required_method else ""
        raise TypeError(
            f"ax must be a Plotato Axes instance exposing '_handle{method_hint}' and '_id', "
            f"got {type(ax).__name__}"
        )
    return target, handle, int(axes_id)


def unwrap_axes(ax: Any, *, required_method: str | None = None) -> tuple[Any, int]:
    """Validate and extract ``(FigureHandle, axes_id)`` from a Plotato ``Axes``."""
    _, handle, axes_id = resolve_axes_handle(ax, required_method=required_method)
    return handle, axes_id


def unwrap_container(obj: Any, *, unwrap_pint: bool = True) -> Any:
    """Unwrap Narwhals wrappers and optionally Pint quantities."""
    if _is_narwhals_object(obj) or (
        not isinstance(obj, Mapping)
        and hasattr(obj, "to_native")
        and callable(obj.to_native)
    ):
        native = obj.to_native()
        if native is not obj:
            return unwrap_container(native, unwrap_pint=unwrap_pint)
    if unwrap_pint and (
        _is_pint_quantity(obj)
        or (
            not isinstance(obj, Mapping)
            and hasattr(obj, "magnitude")
            and hasattr(obj, "units")
        )
    ):
        return obj.magnitude
    return obj


def is_pandas_series(obj: Any) -> bool:
    """Return True if ``obj`` appears to be a ``pandas.Series`` without importing pandas."""
    mod = getattr(type(obj), "__module__", "")
    return (
        mod.startswith("pandas")
        and hasattr(obj, "index")
        and not hasattr(obj, "columns")
    )


def is_missing_scalar(val: Any, *, nonfinite_is_missing: bool = False) -> bool:
    """Return True for ``None``, ``NaN``, masked scalars, ``pd.NA``, or ``NaT``."""
    if val is None or val is np.ma.masked:
        return True
    if isinstance(val, (bool, np.bool_)):
        return False
    if type(val).__name__ in ("NAType", "NaTType"):
        return True
    if isinstance(val, np.datetime64):
        return bool(np.isnat(val))
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        return (not math.isfinite(fv)) if nonfinite_is_missing else math.isnan(fv)
    if isinstance(val, (complex, np.complexfloating)):
        return math.isnan(val.real) or math.isnan(val.imag)
    return False


def coerce_single_color_str(color: Any) -> str | None:
    """Normalize an optional color spec via ``_coerce_single_color`` and enforce ``str | None``."""
    if color is None:
        return None
    coerced = _coerce_single_color(color)
    if coerced is None:
        return None
    if not isinstance(coerced, str):
        raise TypeError(
            f"Expected a color string or RGB(A) sequence, got {type(color).__name__}"
        )
    return coerced


def normalize_color_str(
    color: Any,
    *,
    strip_empty: bool = False,
    keep_alpha: bool = True,
) -> str | None:
    """Convert a string or RGB/RGBA color spec to a Rust-compatible color string."""
    if color is None:
        return None
    if isinstance(color, str):
        return (color.strip() or None) if strip_empty else color
    return to_hex(color, keep_alpha=keep_alpha)


def coerce_palette_color(color: Any) -> str | None:
    """Normalize a color spec (str, custom name, RGB/RGBA sequence) for clinical/phylo tracks."""
    if is_missing_scalar(color, nonfinite_is_missing=True):
        return None
    if isinstance(color, str):
        text = color.strip()
        if not text:
            return None
        custom = _CUSTOM_COLORS.get(text) or _CUSTOM_COLORS.get(text.lower())
        if custom is not None:
            if isinstance(custom, str):
                return custom
            return rgba_to_hex(
                custom, include_alpha=(len(custom) == 4 and float(custom[3]) < 1.0)
            )
        return text
    if isinstance(color, (tuple, list, np.ndarray)):
        rgba = parse_color_rgba(color)
        return rgba_to_hex(rgba, include_alpha=(rgba[3] < 1.0))
    raise TypeError(f"Unsupported color specification type: {type(color).__name__}")


def unwrap_raw(values: Any, *, data: Any = None, name: str = "values") -> Any:
    """Resolve optional ``data[values]`` columns and unwrap Narwhals/Pint containers."""
    if data is not None and isinstance(values, str):
        raw = _get_column(unwrap_container(data, unwrap_pint=False), values)
    elif isinstance(values, (str, bytes)):
        raise TypeError(
            f"{name} cannot be a string unless 'data' is provided (got {values!r})"
        )
    else:
        raw = values
    return unwrap_container(raw, unwrap_pint=True)


def raw_to_numpy_array(raw: Any, *, preserve_complex: bool = False) -> np.ndarray:
    """Convert Series, DataArray, PyArrow Array, sequence, or iterable to an ndarray."""
    if (
        not isinstance(raw, (np.ndarray, Sequence, Mapping))
        and not hasattr(raw, "to_numpy")
        and not hasattr(raw, "values")
        and isinstance(raw, Iterable)
    ):
        raw = list(raw)

    if isinstance(raw, np.ma.MaskedArray):
        fill = complex(np.nan, np.nan) if np.iscomplexobj(raw) else np.nan
        return np.asarray(np.ma.filled(raw, fill))

    if hasattr(raw, "to_numpy") and callable(raw.to_numpy):
        if not preserve_complex:
            try:
                return np.asarray(raw.to_numpy(dtype=np.float64, na_value=np.nan))
            except (TypeError, ValueError):
                pass
        try:
            arr = raw.to_numpy()
        except (TypeError, ValueError, RuntimeError):
            try:
                arr = raw.to_numpy(zero_copy_only=False)
            except (TypeError, ValueError, RuntimeError):
                if hasattr(raw, "to_list") and callable(raw.to_list):
                    arr = np.asarray(raw.to_list())
                else:
                    raise
        return np.asarray(arr)

    if hasattr(raw, "values") and not isinstance(raw, Mapping):
        return np.asarray(unwrap_container(raw.values, unwrap_pint=True))

    return np.asarray(raw)


def to_float64_ndarray(raw: Any) -> npt.NDArray[np.float64]:
    """Convert any array-like container (preserving shape) to ``float64``."""
    arr = raw_to_numpy_array(unwrap_container(raw, unwrap_pint=True))
    if arr.dtype == object:
        flat = [
            math.nan if is_missing_scalar(v) else float(v) for v in arr.ravel().tolist()
        ]
        return np.asarray(flat, dtype=np.float64).reshape(arr.shape)
    return np.asarray(arr, dtype=np.float64) if arr.dtype != np.float64 else arr


def coerce_1d_float64(
    values: Any,
    *,
    data: Any = None,
    name: str = "values",
    allow_scalar: bool = False,
    allow_none_empty: bool = False,
    reject_none_or_bool: bool = False,
    reject_bool_dtype: bool = False,
    reject_complex: bool = False,
    ravel_nd: bool = False,
    blank_str_as_nan: bool = False,
    missing_str_set: frozenset[str] | None = None,
    unparseable_as_nan: bool = False,
    nonfinite_is_missing: bool = False,
) -> npt.NDArray[np.float64]:
    """Coerce a 1D array-like, Series, or column key into contiguous ``float64``."""
    if values is None:
        if allow_none_empty:
            return np.empty(0, dtype=np.float64)
        raise ValueError(f"{name} must not be None")

    raw = unwrap_raw(values, data=data, name=name)
    if reject_none_or_bool and (raw is None or isinstance(raw, (bool, np.bool_))):
        raise TypeError(
            f"{name} must be a 1D numeric sequence, got {type(raw).__name__}"
        )

    if (
        allow_scalar
        and isinstance(raw, (int, float, np.number))
        and not isinstance(raw, (bool, np.bool_))
    ):
        return np.array([float(raw)], dtype=np.float64)

    arr = raw_to_numpy_array(raw, preserve_complex=reject_complex)

    if reject_bool_dtype and np.issubdtype(arr.dtype, np.bool_):
        raise TypeError(f"boolean arrays are not valid numeric {name} inputs")

    if reject_complex and np.issubdtype(arr.dtype, np.complexfloating):
        raise TypeError(f"{name} must be real-valued, got complex dtype {arr.dtype}")

    if arr.ndim == 0:
        if allow_scalar:
            return np.array([float(arr)], dtype=np.float64)
        raise ValueError(f"{name} must be 1-dimensional, got a 0D scalar")

    if arr.ndim > 1:
        if ravel_nd or (arr.ndim == 2 and (arr.shape[0] == 1 or arr.shape[1] == 1)):
            arr = arr.reshape(-1)
        else:
            raise ValueError(f"{name} must be 1-dimensional, got shape {arr.shape}")

    if arr.size == 0:
        return np.empty(0, dtype=np.float64)

    if arr.dtype == object or (
        (blank_str_as_nan or missing_str_set is not None or unparseable_as_nan)
        and arr.dtype.kind in ("U", "S")
    ):
        items = arr.tolist()
        if reject_complex and any(
            isinstance(item, (complex, np.complexfloating)) for item in items
        ):
            raise TypeError(f"{name} must be real-valued, got complex elements")
        cleaned = np.empty(len(items), dtype=np.float64)
        for idx, item in enumerate(items):
            if is_missing_scalar(item, nonfinite_is_missing=nonfinite_is_missing):
                cleaned[idx] = math.nan
            elif isinstance(item, str) and (
                (blank_str_as_nan and not item.strip())
                or (
                    missing_str_set is not None
                    and item.strip().lower() in missing_str_set
                )
            ):
                cleaned[idx] = math.nan
            else:
                try:
                    cleaned[idx] = float(item)
                except (TypeError, ValueError) as exc:
                    if unparseable_as_nan:
                        cleaned[idx] = math.nan
                    else:
                        raise ValueError(
                            f"{name} contains non-numeric value at index {idx}: {item!r}"
                        ) from exc
        return np.ascontiguousarray(cleaned, dtype=np.float64)

    return np.ascontiguousarray(arr, dtype=np.float64)


def coerce_nonneg_int(val: Any, name: str) -> int:
    """Convert an integer-like scalar (rejecting booleans and non-integers) to ``int >= 0``."""
    val = unwrap_container(val, unwrap_pint=True)
    if isinstance(val, bool):
        raise TypeError(f"{name} must be a non-negative integer, got bool ({val!r})")
    if isinstance(val, (int, np.integer)):
        iv = int(val)
    elif isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv) or not fv.is_integer():
            raise ValueError(f"{name} must be an integer, got {val!r}")
        iv = int(fv)
    else:
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}")
    if iv < 0:
        raise ValueError(f"{name} must be >= 0, got {iv}")
    return iv


def first_not_none(*values: Any, default: Any = None) -> Any:
    """Return the first non-``None`` item in ``values``, or ``default``."""
    for v in values:
        if v is not None:
            return v
    return default


def validate_int_min(value: int, name: str, *, minimum: int = 1) -> int:
    """Validate that ``value`` is a non-bool integer >= ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    ival = int(value)
    if ival < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {ival}")
    return ival


def resolve_colormap(
    ax: Any,
    cmap: Any,
    *,
    cmap_kw: dict[str, Any] | None = None,
    default: str | None = "Viridis",
) -> str:
    """Resolve a colormap spec into a Rust-registered colormap name."""
    reg = getattr(ax, "_register_cmap", None)
    if callable(reg):
        return (
            str(reg(cmap, cmap_kw=cmap_kw)) if cmap_kw is not None else str(reg(cmap))
        )
    if cmap is None:
        return (resolve_cmap_name(rc["cmap"]) if default is None else default) or "Fire"
    if isinstance(cmap, Colormap):
        return cmap.to_plotato_name()
    return resolve_cmap_name(str(cmap)) or str(cmap)


def maybe_add_guides(
    ax: Any,
    mappable: Any = None,
    *,
    colorbar: Any = None,
    colorbar_kw: dict[str, Any] | None = None,
    legend: Any = None,
    legend_kw: dict[str, Any] | None = None,
) -> None:
    """Forward optional ``colorbar`` / ``legend`` triggers through ``ax._maybe_add_guides``."""
    fn = getattr(ax, "_maybe_add_guides", None)
    if callable(fn):
        fn(
            mappable,
            colorbar=colorbar if mappable is not None else None,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )


def mark_user_bounds(ax: Any, *, aspect: bool = False, invert_y: bool = False) -> None:
    """Mark projection-configured limits/aspect flags on ``ax`` when attributes exist."""
    for attr in (
        "_user_xlim",
        "_user_ylim",
        *(("_user_aspect",) if aspect else ()),
        *(("_user_invert_y",) if invert_y else ()),
    ):
        if hasattr(ax, attr):
            setattr(ax, attr, True)


def fmt_clean_number(val: float, *, decimals: int = 4, int_tol: float = 1e-9) -> str:
    """Format a finite float cleanly without trailing zeros or ``'-0'``."""
    if not math.isfinite(val):
        return ""
    rounded = round(val)
    if abs(val - rounded) < int_tol:
        return "0" if rounded == 0 else str(int(rounded))
    text = f"{val:.{decimals}f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _spec_color_to_rgba(obj: Any) -> tuple[float, float, float, float] | None:
    if obj is None:
        return None
    if isinstance(obj, str):
        try:
            return parse_color_rgba(obj)
        except Exception:
            return None
    if isinstance(obj, Mapping) and {"r", "g", "b"}.issubset(obj):
        return (
            float(obj["r"]),
            float(obj["g"]),
            float(obj["b"]),
            float(obj.get("a", 1.0)),
        )
    return None


def inspect_axes_theme(
    handle: Any, axes_id: int
) -> tuple[bool, str, str, tuple[float, float] | None]:
    """Inspect ``(is_dark, axes_bg_hex, label_color_hex, xlim)`` from a figure spec."""
    try:
        doc = json.loads(handle.spec_meta_json())
    except Exception:
        return False, "#ffffff", "#1f2937", None

    theme = doc.get("theme") or {}
    theme_bg = _spec_color_to_rgba(theme.get("axes_facecolor")) or (1.0, 1.0, 1.0, 1.0)
    theme_lbl = _spec_color_to_rgba(theme.get("label_color")) or (0.12, 0.16, 0.22, 1.0)

    ax_bg = theme_bg
    xlim: tuple[float, float] | None = None
    for ax_spec in doc.get("axes") or ():
        if int(ax_spec.get("id", -1)) == axes_id:
            cfg = ax_spec.get("config") or {}
            cand_bg = _spec_color_to_rgba(cfg.get("facecolor"))
            if cand_bg is not None:
                ax_bg = cand_bg
            raw_xlim = cfg.get("xlim")
            if isinstance(raw_xlim, (list, tuple)) and len(raw_xlim) == 2:
                xlim = (float(raw_xlim[0]), float(raw_xlim[1]))
            break

    lum = 0.2126 * ax_bg[0] + 0.7152 * ax_bg[1] + 0.0722 * ax_bg[2]
    is_dark = lum < 0.45
    bg_hex = rgba_to_hex(ax_bg, include_alpha=False)
    lbl_hex = "#e6edf3" if is_dark else rgba_to_hex(theme_lbl, include_alpha=False)
    return is_dark, bg_hex, lbl_hex, xlim


class FigureResultMixin:
    """Shared figure-forwarding helpers for Plotato structured result containers."""

    fig: Any

    @property
    def figure(self) -> Any:
        """Parent :class:`~plotato.figure.Figure`."""
        return self.fig

    def save(
        self,
        path: str | os.PathLike[str] | Any,
        dpi: float | None = None,
        backend: str | None = None,
        format: str | None = None,
        **kwargs: Any,
    ) -> Path | None:
        """Save the underlying figure to a file path or writable buffer."""
        return self.fig.save(path, dpi=dpi, backend=backend, format=format, **kwargs)

    def savefig(
        self,
        path: str | os.PathLike[str] | Any,
        dpi: float | None = None,
        backend: str | None = None,
        format: str | None = None,
        **kwargs: Any,
    ) -> Path | None:
        """Matplotlib/Seaborn-compatible alias for :meth:`save`."""
        return self.save(path, dpi=dpi, backend=backend, format=format, **kwargs)

    def show(self, **kwargs: Any) -> Any:
        """Display the underlying figure interactively via :meth:`Figure.show`."""
        return self.fig.show(**kwargs)

    def to_svg(self) -> str:
        """Render the underlying figure to an SVG string."""
        return self.fig.to_svg()

    def to_png(self, dpi: float | None = None, backend: str | None = None) -> bytes:
        """Render the underlying figure to PNG bytes."""
        return self.fig.to_png(dpi=dpi, backend=backend)

    def to_pdf(self) -> bytes:
        """Render the underlying figure to PDF bytes."""
        return self.fig.to_pdf()

    def to_html(self) -> str:
        """Render the underlying figure to an interactive HTML document string."""
        return self.fig.to_html()

    def to_typst(self) -> str:
        """Render the underlying figure to Typst markup."""
        return self.fig.to_typst()

    def _repr_mimebundle_(
        self,
        include: Sequence[str] | set[str] | str | None = None,
        exclude: Sequence[str] | set[str] | str | None = None,
    ) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
        return self.fig._repr_mimebundle_(include=include, exclude=exclude)

    def _repr_svg_(self) -> str | None:
        return self.fig._repr_svg_()

    def _repr_html_(self) -> str | None:
        return self.fig._repr_html_()


class MappingResultMixin:
    """Shared dictionary-style lookup and serialization mixin for result dataclasses."""

    _DICT_KEYS: ClassVar[tuple[str, ...]] = ()
    _EXTRA_KEYS: ClassVar[tuple[str, ...]] = ()
    _KEY_ALIASES: ClassVar[Mapping[str, str]] = {}

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary summary of the primary result fields."""
        return {k: getattr(self, k) for k in self._DICT_KEYS}

    def keys(self) -> tuple[str, ...]:
        """Return supported string keys for mapping-style access."""
        return self._DICT_KEYS + self._EXTRA_KEYS

    def get(self, key: str, default: Any = None) -> Any:
        """Return a named field or ``default`` when absent."""
        try:
            return self[key]
        except KeyError:
            return default

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            target = self._KEY_ALIASES.get(key, key)
            if key in self.keys() or target in self.keys():
                return getattr(self, target)
            raise KeyError(f"Unknown {type(self).__name__} key: {key!r}")
        raise KeyError(key)


class TupleResultMixin(MappingResultMixin):
    """Adds 2-tuple unpacking and integer indexing on top of :class:`MappingResultMixin`."""

    _TUPLE_ATTRS: ClassVar[tuple[str, ...]] = ()

    def __iter__(self) -> Iterator[Any]:
        for attr in self._TUPLE_ATTRS:
            yield getattr(self, attr)

    def __len__(self) -> int:
        return len(self._TUPLE_ATTRS)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, int):
            try:
                attr = self._TUPLE_ATTRS[key]
            except IndexError as exc:
                raise IndexError(
                    f"{type(self).__name__} index out of range: {key!r}"
                ) from exc
            return getattr(self, attr)
        return super().__getitem__(key)
