"""Shared 2D colormap/norm style resolution and cell annotation helpers for Plotato Axes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any
from collections.abc import Sequence
from ._typing import (
    ColorLike,
    ColorSequence,
    ColormapLike,
    LabelLike,
    LevelsLike,
    NormLike,
)
import numpy as np
from . import plot_types as _plot_types
from ._axes_helpers import (
    _VALID_EXTEND,
    Mappable,
    _compute_nice_level_edges,
    _is_diverging_cmap,
    _parse_pctile_spec,
    _parse_std_spec,
    _unwrap_plotato_spec,
)
from .colors import Colormap, parse_color_rgba
from .rc import rc
from .scales import DiscreteNorm, DivergingNorm
from .scales import Norm as _resolve_norm
from .units import edges as _compute_edges

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


def _straddles_zero(lo_val: float, hi_val: float) -> bool:
    """Return True when ``[lo_val, hi_val]`` genuinely spans zero beyond numerical roundoff."""
    if not (lo_val < 0.0 < hi_val):
        return False
    span = hi_val - lo_val
    if not (np.isfinite(span) and span > 0.0):
        return False
    tol = 1e-9 * span
    return (-lo_val) > tol and hi_val > tol


class _Axes2DStyleMixin(_MixinBase):
    """Shared 2D colormap/norm style resolution and cell annotation helpers for Plotato Axes."""

    def _resolve_2d_style(
        self,
        values: LevelsLike,
        *,
        cmap: ColormapLike | None = None,
        colormap: ColormapLike | None = None,
        colors: ColorLike | ColorSequence | None = None,
        cmap_kw: dict[str, object] | None = None,
        sequential: bool = False,
        cyclic: bool = False,
        diverging: bool | None = None,
        qualitative: bool = False,
        norm: NormLike | None = None,
        norm_kw: dict[str, Any] | None = None,
        levels: LevelsLike | None = None,
        values_centers: Any = None,
        discrete: bool | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        default_discrete: bool = False,
        preserve_existing_boundary_norm: bool = False,
    ) -> Mappable:
        """Unified 2D colormap, bounds, norm, and discrete-levels pipeline."""
        if extend is not None and str(extend).strip().lower() not in _VALID_EXTEND:
            raise ValueError(
                f"extend must be one of {sorted(_VALID_EXTEND)}, got {extend!r}"
            )
        if norm is not None and vcenter is not None:
            raise ValueError("Cannot specify both 'norm' and 'vcenter'")

        raw_cmap = cmap if cmap is not None else colormap
        if raw_cmap is None and colors is not None:
            if isinstance(colors, str):
                raw_cmap = Colormap([colors, colors])
            elif isinstance(colors, (list, tuple, np.ndarray)):
                raw_cmap = Colormap(list(colors))

        eff_norm = norm
        if eff_norm is not None and norm_kw:
            eff_norm = _resolve_norm(eff_norm, **norm_kw)
        elif eff_norm is not None and (
            isinstance(eff_norm, str) or not hasattr(eff_norm, "to_plotato_spec")
        ):
            # Coerce Matplotlib norms (e.g. `matplotlib.colors.BoundaryNorm`) and string names
            # early so explicit boundaries are preserved cleanly before level inference.
            if not isinstance(eff_norm, dict):
                eff_norm = _resolve_norm(eff_norm)

        # Extract any explicit discrete boundaries already encoded on `eff_norm`
        # (e.g. `BoundaryNorm`, `DiscreteNorm`, or `{"kind": "boundary", "boundaries": ...}`).
        norm_explicit_boundaries: list[float] | None = None
        if eff_norm is not None:
            raw_b = None
            if isinstance(eff_norm, dict) and str(eff_norm.get("kind", "")).lower() in (
                "boundary",
                "discrete",
            ):
                raw_b = eff_norm.get("boundaries")
            elif getattr(eff_norm, "kind", None) in ("boundary", "discrete"):
                raw_b = getattr(eff_norm, "boundaries", None)
                if raw_b is None:
                    raw_b = getattr(eff_norm, "levels", None)
            elif hasattr(eff_norm, "boundaries"):
                raw_b = getattr(eff_norm, "boundaries", None)
            if raw_b is not None:
                b_arr = np.asarray(raw_b, dtype=np.float64).ravel()
                b_arr = b_arr[np.isfinite(b_arr)]
                if b_arr.size >= 2:
                    norm_explicit_boundaries = b_arr.tolist()

        lo: float | None = float(vmin) if vmin is not None else None
        hi: float | None = float(vmax) if vmax is not None else None
        norm_has_vmin = False
        norm_has_vmax = False
        if eff_norm is not None:
            norm_vmin = getattr(eff_norm, "vmin", None)
            if norm_vmin is not None:
                norm_has_vmin = True
                if lo is None:
                    lo = float(norm_vmin)
            norm_vmax = getattr(eff_norm, "vmax", None)
            if norm_vmax is not None:
                norm_has_vmax = True
                if hi is None:
                    hi = float(norm_vmax)

        lo_inferred = lo is None
        hi_inferred = hi is None
        arr = np.asarray(values, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if lo is None or hi is None:
            if finite.size == 0:
                auto_lo, auto_hi = 0.0, 1.0
            elif robust is not None and robust is not False:
                if robust is True:
                    pmin, pmax = 2.0, 98.0
                elif isinstance(robust, (tuple, list, np.ndarray)) and len(robust) == 2:
                    pmin, pmax = float(robust[0]), float(robust[1])
                else:
                    pct = float(robust)
                    if pct <= 50.0:
                        pmin, pmax = pct, 100.0 - pct
                    else:
                        tail = (100.0 - pct) * 0.5
                        pmin, pmax = tail, 100.0 - tail
                auto_lo = float(np.percentile(finite, pmin))
                auto_hi = float(np.percentile(finite, pmax))
            else:
                auto_lo = float(np.min(finite))
                auto_hi = float(np.max(finite))
            if lo is None:
                lo = auto_lo
            if hi is None:
                hi = auto_hi

        # Clamp inferred near-zero numerical roundoff before automatic level generation
        # so tiny excursions like -5e-10 on [0, 1] or +5e-10 on [-1, 0] do not snap
        # outward into an extra negative/positive step and trigger diverging auto-detection.
        if lo < 0.0 < hi:
            inferred_span = hi - lo
            if np.isfinite(inferred_span) and inferred_span > 0.0:
                inferred_tol = 1e-9 * inferred_span
                if lo_inferred and (-lo) <= inferred_tol:
                    lo = 0.0
                if hi_inferred and hi <= inferred_tol:
                    hi = 0.0

        if positive and vmin is None:
            lo = 0.0
        if negative and vmax is None:
            hi = 0.0
        if symmetric:
            m = max(abs(lo), abs(hi))
            lo, hi = -m, m

        resolved_levels: list[float] | None = None
        if values_centers is not None:
            vc_arr = np.asarray(values_centers, dtype=np.float64).ravel()
            edges = _compute_edges(vc_arr).tolist()
            if len(edges) >= 2:
                resolved_levels = [float(v) for v in edges]
        elif levels is not None:
            if isinstance(levels, (int, np.integer)):
                resolved_levels = _compute_nice_level_edges(lo, hi, int(levels))
            else:
                lvl_arr = np.asarray(levels, dtype=np.float64).ravel()
                lvl_arr = lvl_arr[np.isfinite(lvl_arr)]
                if lvl_arr.size >= 2:
                    if np.any(np.diff(lvl_arr) <= 0.0):
                        raise ValueError("levels must be strictly increasing")
                    resolved_levels = lvl_arr.tolist()
        elif norm_explicit_boundaries is not None:
            resolved_levels = list(norm_explicit_boundaries)
        elif discrete is True or (discrete is None and default_discrete):
            n_target = 10
            if isinstance(raw_cmap, Colormap):
                if raw_cmap.discrete is not None:
                    n_target = max(2, int(raw_cmap.discrete))
                elif (
                    getattr(raw_cmap, "listmode", None) != "discrete"
                    and not raw_cmap._is_builtin
                    and 2 <= len(raw_cmap._stops) <= 16
                ):
                    n_target = len(raw_cmap._stops)
            resolved_levels = _compute_nice_level_edges(lo, hi, n_target)

        if nozero and resolved_levels is not None:
            scale_ref = max(abs(resolved_levels[0]), abs(resolved_levels[-1]), 1e-300)
            filtered = [v for v in resolved_levels if abs(v) > 1e-12 * scale_ref]
            if len(filtered) >= 2:
                resolved_levels = filtered

        will_wrap_discrete = (
            resolved_levels is not None
            and len(resolved_levels) >= 2
            and discrete is not False
            and (
                discrete is True
                or default_discrete
                or levels is not None
                or values_centers is not None
            )
        )
        if resolved_levels is not None and len(resolved_levels) >= 2:
            if (
                vmin is None
                and not symmetric
                and (will_wrap_discrete or not norm_has_vmin)
            ):
                lo = resolved_levels[0]
            if (
                vmax is None
                and not symmetric
                and (will_wrap_discrete or not norm_has_vmax)
            ):
                hi = resolved_levels[-1]

        auto_div_enabled = bool(rc.get("cmap.autodiverging", True))
        if raw_cmap is None:
            if cyclic:
                raw_cmap = "twilight"
            elif diverging is True:
                raw_cmap = rc.get("cmap.diverging", "BuRd")
            elif qualitative:
                raw_cmap = "tab10"
            elif sequential or diverging is False:
                raw_cmap = self._default_cmap()
            elif (
                not positive
                and not negative
                and auto_div_enabled
                and _straddles_zero(lo, hi)
            ):
                raw_cmap = rc.get("cmap.diverging", "BuRd")
        resolved_cmap = self._register_cmap(raw_cmap, cmap_kw=cmap_kw)

        if vcenter is not None and eff_norm is None:
            eff_norm = DivergingNorm(
                vcenter=float(vcenter), vmin=lo, vmax=hi, fair=True
            )
        elif (
            eff_norm is None
            and vcenter is None
            and not symmetric
            and not positive
            and not negative
            and diverging is not False
            and not sequential
            and (diverging is True or auto_div_enabled)
            and _straddles_zero(lo, hi)
            and _is_diverging_cmap(raw_cmap, resolved_cmap)
        ):
            eff_norm = DivergingNorm(vcenter=0.0, vmin=lo, vmax=hi, fair=True)

        if resolved_levels is not None and len(resolved_levels) >= 2:
            if isinstance(eff_norm, DivergingNorm):
                if vmin is None and not symmetric and eff_norm.vmin is None:
                    eff_norm.vmin = lo
                if vmax is None and not symmetric and eff_norm.vmax is None:
                    eff_norm.vmax = hi
            if (
                isinstance(raw_cmap, Colormap)
                and getattr(raw_cmap, "listmode", None) == "discrete"
            ):
                n_bins = max(1, len(resolved_levels) - 1)
                self._cmap_counter += 1
                unique_disc = f"__mp_disc_{self._id}_{self._cmap_counter}"
                disc_lut = raw_cmap.to_discrete_cyclic_lut(n_bins, 256)
                self._handle.register_colormap(unique_disc, disc_lut)
                self._registered_cmaps[unique_disc] = Colormap(
                    [
                        (r / 255.0, g / 255.0, b / 255.0, a / 255.0)
                        for r, g, b, a in disc_lut
                    ]
                )
                resolved_cmap = unique_disc
            if will_wrap_discrete:
                if getattr(eff_norm, "kind", None) not in ("boundary", "discrete"):
                    eff_norm = DiscreteNorm(resolved_levels, norm=eff_norm)

        if eff_norm is not None:
            norm_spec = _unwrap_plotato_spec(eff_norm)
            existing_kind = getattr(self, "_color_norm_kind", None)
            has_existing_mappable = bool(getattr(self, "collections", ()))
            if not (
                preserve_existing_boundary_norm
                and (existing_kind in ("boundary", "discrete") or has_existing_mappable)
            ):
                self._handle.format_axes(self._id, color_norm=norm_spec)
                self._record_color_norm_kind(norm_spec)

        mappable = Mappable(
            resolved_cmap,
            float(lo),
            float(hi),
            self._id,
            levels=resolved_levels,
            norm=eff_norm,
            extend=extend,
            discrete=discrete,
        )
        self._last_mappable = mappable
        return mappable

    def _annotate_2d_cells(
        self,
        arr: np.ndarray,
        x_centers: np.ndarray,
        y_centers: np.ndarray,
        mappable: Mappable,
        *,
        alpha: float = 1.0,
        fmt: Any = None,
        default_fontsize: float = 7.5,
        labels: bool | LabelLike = True,
        labels_kw: Mapping[str, object] | None = None,
    ) -> None:
        """Emit per-cell numeric labels on 2D plots with automatic dark/light contrast."""
        from .tickers import SimpleFormatter

        kw = dict(labels_kw) if labels_kw is not None else {}
        explicit_color = kw.pop("color", kw.pop("c", None))
        eff_fmt = kw.pop("fmt", fmt)
        if eff_fmt is None and isinstance(labels, str):
            eff_fmt = labels
        elif eff_fmt is None and callable(labels):
            eff_fmt = labels
        default_formatter = (
            SimpleFormatter(precision=2, zerotrim=True) if eff_fmt is None else None
        )
        eff_fs = kw.pop("fontsize", kw.pop("size", default_fontsize))
        eff_ha = kw.pop("ha", kw.pop("horizontalalignment", "center"))
        eff_va = kw.pop("va", kw.pop("verticalalignment", "center"))

        cm: Colormap | None = None
        u_arr: np.ndarray | None = None
        bg_rgb = (1.0, 1.0, 1.0)
        if explicit_color is None:
            cm = self._registered_cmaps.get(mappable.colormap)
            if cm is None:
                cm = Colormap(mappable.colormap)
            u_arr = _plot_types._eval_norm_array(
                arr, mappable.vmin, mappable.vmax, mappable.norm
            )
            if self._facecolor is not None:
                try:
                    fr, fg, fb, _ = parse_color_rgba(self._facecolor)
                    bg_rgb = (fr, fg, fb)
                except (ValueError, KeyError, TypeError):
                    bg_rgb = (1.0, 1.0, 1.0)
            elif self._figure is not None:
                theme_name = str(getattr(self._figure, "_theme", "")).strip().lower()
                if theme_name == "dark":
                    bg_rgb = (0.11, 0.12, 0.14)

        eff_alpha = max(0.0, min(1.0, float(alpha)))
        nrows, ncols = arr.shape
        for r in range(nrows):
            yc = float(y_centers[r])
            for c in range(ncols):
                val = float(arr[r, c])
                if not np.isfinite(val):
                    continue
                if explicit_color is not None:
                    txt_col = explicit_color
                else:
                    assert cm is not None and u_arr is not None
                    rgba = cm.sample_rgba(float(u_arr[r, c]))
                    a_blend = max(0.0, min(1.0, float(rgba[3]) * eff_alpha))
                    rr = rgba[0] * a_blend + bg_rgb[0] * (1.0 - a_blend)
                    gg = rgba[1] * a_blend + bg_rgb[1] * (1.0 - a_blend)
                    bb = rgba[2] * a_blend + bg_rgb[2] * (1.0 - a_blend)
                    luma = 0.2126 * rr + 0.7152 * gg + 0.0722 * bb
                    txt_col = "#ffffff" if luma < 0.45 else "#111827"

                if default_formatter is not None:
                    txt = default_formatter(val)
                elif callable(eff_fmt):
                    txt = str(eff_fmt(val))
                elif "%" in str(eff_fmt):
                    txt = str(eff_fmt) % val
                else:
                    txt = format(val, str(eff_fmt))

                self.text(
                    float(x_centers[c]),
                    yc,
                    txt,
                    color=txt_col,
                    fontsize=eff_fs,
                    ha=eff_ha,
                    va=eff_va,
                    **kw,
                )

    def _draw_2d_stat_reduction(
        self,
        x_num: np.ndarray,
        y_2d: np.ndarray,
        *,
        means: bool,
        medians: bool,
        barstds: bool | float | Sequence[float],
        boxstds: bool | float | Sequence[float],
        shadestds: bool | float | Sequence[float],
        fadestds: bool | float | Sequence[float],
        barpctiles: bool | float | Sequence[float],
        boxpctiles: bool | float | Sequence[float],
        shadepctiles: bool | float | Sequence[float],
        fadepctiles: bool | float | Sequence[float],
        color: str | None,
        alpha: float,
        zorder: int | None,
    ) -> np.ndarray:
        """Compute 2D column-wise mean/median and draw requested std/percentile envelopes and bars."""
        if y_2d.shape[0] == x_num.size:
            data_mat = y_2d
            axis = 1
        elif y_2d.shape[1] == x_num.size:
            data_mat = y_2d
            axis = 0
        else:
            data_mat = y_2d
            axis = 1

        use_median = bool(medians) or (
            not means
            and any(
                v is not None and v is not False
                for v in (barpctiles, boxpctiles, shadepctiles, fadepctiles)
            )
        )
        center = (
            np.nanmedian(data_mat, axis=axis)
            if use_median
            else np.nanmean(data_mat, axis=axis)
        )
        std = (
            np.nanstd(data_mat, axis=axis)
            if any(
                v is not None and v is not False
                for v in (barstds, boxstds, shadestds, fadestds)
            )
            else None
        )

        # Back-to-front: fade -> shade -> bar -> box
        if fadestds is not None and fadestds is not False and std is not None:
            s_lo, s_hi = _parse_std_spec(fadestds, (-3.0, 3.0))
            self.fill_between(
                x_num,
                center + s_lo * std,
                center + s_hi * std,
                color=color,
                alpha=0.15,
                zorder=zorder,
            )
        if fadepctiles is not None and fadepctiles is not False:
            p_lo, p_hi = _parse_pctile_spec(fadepctiles, (10.0, 90.0))
            lo_arr, hi_arr = np.nanpercentile(data_mat, [p_lo, p_hi], axis=axis)
            self.fill_between(
                x_num, lo_arr, hi_arr, color=color, alpha=0.15, zorder=zorder
            )

        if shadestds is not None and shadestds is not False and std is not None:
            s_lo, s_hi = _parse_std_spec(shadestds, (-1.0, 1.0))
            self.fill_between(
                x_num,
                center + s_lo * std,
                center + s_hi * std,
                color=color,
                alpha=0.35,
                zorder=zorder,
            )
        if shadepctiles is not None and shadepctiles is not False:
            p_lo, p_hi = _parse_pctile_spec(shadepctiles, (25.0, 75.0))
            lo_arr, hi_arr = np.nanpercentile(data_mat, [p_lo, p_hi], axis=axis)
            self.fill_between(
                x_num, lo_arr, hi_arr, color=color, alpha=0.35, zorder=zorder
            )

        if barstds is not None and barstds is not False and std is not None:
            s_lo, s_hi = _parse_std_spec(barstds, (-3.0, 3.0))
            lo_err = np.abs(s_lo * std)
            hi_err = np.abs(s_hi * std)
            self.errorbar(
                x_num,
                center,
                yerr=np.vstack([lo_err, hi_err]),
                color=color,
                linewidth=1.0,
                capsize=2.5,
                marker=None,
                alpha=float(alpha),
                zorder=zorder,
            )
        if barpctiles is not None and barpctiles is not False:
            p_lo, p_hi = _parse_pctile_spec(barpctiles, (0.0, 100.0))
            lo_arr, hi_arr = np.nanpercentile(data_mat, [p_lo, p_hi], axis=axis)
            self.errorbar(
                x_num,
                center,
                yerr=np.vstack(
                    [np.maximum(0.0, center - lo_arr), np.maximum(0.0, hi_arr - center)]
                ),
                color=color,
                linewidth=1.0,
                capsize=2.5,
                marker=None,
                alpha=float(alpha),
                zorder=zorder,
            )

        if boxstds is not None and boxstds is not False and std is not None:
            s_lo, s_hi = _parse_std_spec(boxstds, (-1.0, 1.0))
            lo_err = np.abs(s_lo * std)
            hi_err = np.abs(s_hi * std)
            self.errorbar(
                x_num,
                center,
                yerr=np.vstack([lo_err, hi_err]),
                color=color,
                linewidth=3.5,
                capsize=0.0,
                marker=None,
                alpha=float(alpha),
                zorder=zorder,
            )
        if boxpctiles is not None and boxpctiles is not False:
            p_lo, p_hi = _parse_pctile_spec(boxpctiles, (25.0, 75.0))
            lo_arr, hi_arr = np.nanpercentile(data_mat, [p_lo, p_hi], axis=axis)
            self.errorbar(
                x_num,
                center,
                yerr=np.vstack(
                    [np.maximum(0.0, center - lo_arr), np.maximum(0.0, hi_arr - center)]
                ),
                color=color,
                linewidth=3.5,
                capsize=0.0,
                marker=None,
                alpha=float(alpha),
                zorder=zorder,
            )

        return np.asarray(center, dtype=np.float64)
