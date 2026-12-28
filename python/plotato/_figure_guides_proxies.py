"""Colorbar outline, axes, and handle proxy classes for Plotato Figure."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
from ._typing import ColorLike, ColorSequence
from .axes import (
    _coerce_fontsize_pt,
)

if TYPE_CHECKING:
    from .figure import Figure


class _ColorbarOutlineProxy:
    """Lightweight Matplotlib-compatible colorbar outline proxy."""

    def set_linewidth(self, lw: float) -> None:
        self._linewidth = float(lw)

    def set_edgecolor(self, color: ColorLike | ColorSequence) -> None:
        self._edgecolor = color

    def set_visible(self, v: bool) -> None:
        self._visible = bool(v)


class _ColorbarAxesProxy:
    """Proxy for `cb.ax` routing colorbar tick/label mutations to the backing Rust colorbar."""

    def __init__(self, cb: _ColorbarProxy, host_ax: object) -> None:
        self._cb = cb
        self._host_ax = host_ax

    def tick_params(
        self, axis: str = "both", which: str = "major", **kwargs: Any
    ) -> _ColorbarAxesProxy:
        which_norm = str(which).strip().lower()
        labelsize = kwargs.get("labelsize")
        if labelsize is not None:
            self._cb._update(tick_label_size=_coerce_fontsize_pt(labelsize))
        length = kwargs.get("length")
        if which_norm in ("minor", "both") and length is not None:
            if float(length) == 0.0:
                self._cb.minorticks_off()
            elif float(length) > 0.0:
                self._cb.minorticks_on()
        return self

    def set_yticks(
        self,
        ticks: Sequence[float],
        labels: Sequence[object] | None = None,
        **kwargs: object,
    ) -> _ColorbarAxesProxy:
        self._cb.set_ticks(ticks, labels=labels, **kwargs)
        return self

    def set_xticks(
        self,
        ticks: Sequence[float],
        labels: Sequence[object] | None = None,
        **kwargs: object,
    ) -> _ColorbarAxesProxy:
        self._cb.set_ticks(ticks, labels=labels, **kwargs)
        return self

    def set_yticklabels(
        self, labels: Sequence[object], **kwargs: object
    ) -> _ColorbarAxesProxy:
        self._cb.set_ticklabels(labels, **kwargs)
        return self

    def set_xticklabels(
        self, labels: Sequence[object], **kwargs: object
    ) -> _ColorbarAxesProxy:
        self._cb.set_ticklabels(labels, **kwargs)
        return self

    def minorticks_off(self) -> _ColorbarAxesProxy:
        self._cb.minorticks_off()
        return self

    def minorticks_on(self) -> _ColorbarAxesProxy:
        self._cb.minorticks_on()
        return self

    def set_ylabel(self, label: str, **kwargs: Any) -> None:
        self._cb.set_label(label, **kwargs)

    def set_xlabel(self, label: str, **kwargs: Any) -> None:
        self._cb.set_label(label, **kwargs)

    def format(self, **kwargs: Any) -> _ColorbarAxesProxy:
        lbl = kwargs.get("label", kwargs.get("ylabel", kwargs.get("xlabel")))
        ticks = kwargs.get("ticks", kwargs.get("yticks", kwargs.get("xticks")))
        ticklabels = kwargs.get(
            "ticklabels",
            kwargs.get("yticklabels", kwargs.get("xticklabels")),
        )
        labelsize = kwargs.get("labelsize")
        ticklabelsize = kwargs.get("ticklabelsize")
        minor = kwargs.get("minorticks", kwargs.get("tickminor", kwargs.get("minor")))
        self._cb._update(
            label=str(lbl) if lbl is not None else None,
            ticks=[float(v) for v in ticks] if ticks is not None else None,
            ticklabels=[str(s) for s in ticklabels] if ticklabels is not None else None,
            label_size=_coerce_fontsize_pt(labelsize)
            if labelsize is not None
            else None,
            tick_label_size=_coerce_fontsize_pt(ticklabelsize)
            if ticklabelsize is not None
            else None,
            minor_ticks=bool(minor) if minor is not None else None,
        )
        return self

    def __getattr__(self, name: str) -> object:
        if self._host_ax is not None:
            return getattr(self._host_ax, name)
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )


class _ColorbarProxy:
    """Functional Matplotlib/UltraPlot colorbar handle backed by stable Rust colorbar IDs."""

    def __init__(
        self,
        fig: Figure,
        cb_id: int | None,
        *,
        slot_ref: dict[str, object] | None = None,
        host_ax: object = None,
        fallback: object = None,
    ) -> None:
        self._fig = fig
        self._cb_id: int | None = cb_id
        self._slot_ref: dict[str, Any] | None = slot_ref
        self._fallback = fallback if fallback is not None else fig
        self.ax = _ColorbarAxesProxy(self, host_ax)
        self.outline = _ColorbarOutlineProxy()

    def _bind_id(self, cb_id: int | None) -> None:
        self._cb_id = cb_id
        self._slot_ref = None

    def _update(
        self,
        *,
        label: str | None = None,
        ticks: Sequence[float] | None = None,
        ticklabels: Sequence[str] | None = None,
        label_size: float | None = None,
        tick_label_size: float | None = None,
        minor_ticks: bool | None = None,
    ) -> None:
        if self._cb_id is not None:
            self._fig._handle.update_colorbar_by_id(
                self._cb_id,
                label=label,
                ticks=list(ticks) if ticks is not None else None,
                ticklabels=list(ticklabels) if ticklabels is not None else None,
                label_size=label_size,
                tick_label_size=tick_label_size,
                minor_ticks=minor_ticks,
            )
            return
        if self._slot_ref is not None:
            kw = self._slot_ref.setdefault("kw", {})
            if label is not None:
                kw["label"] = label
            if ticks is not None:
                kw["ticks"] = list(ticks)
            if ticklabels is not None:
                kw["formatter"] = {"kind": "fixed", "labels": list(ticklabels)}
            if label_size is not None:
                kw["label_size"] = label_size
            if tick_label_size is not None:
                kw["tick_label_size"] = tick_label_size
            if minor_ticks is not None:
                kw["minor_ticks"] = minor_ticks

    def set_label(
        self,
        label: str,
        *,
        fontsize: float | str | None = None,
        size: float | str | None = None,
        **kw: object,
    ) -> None:
        ls = (
            fontsize
            if fontsize is not None
            else (size if size is not None else kw.get("labelsize"))
        )
        ls_pt = _coerce_fontsize_pt(ls) if ls is not None else None
        self._update(label=str(label), label_size=ls_pt)

    def set_ticks(
        self,
        vals: Sequence[float],
        *,
        labels: Sequence[object] | None = None,
        **kw: object,
    ) -> None:
        tick_list = [float(v) for v in vals]
        str_labels = [str(s) for s in labels] if labels is not None else None
        self._update(ticks=tick_list, ticklabels=str_labels)

    def set_ticklabels(self, labels: Sequence[object], **kw: object) -> None:
        str_labels = [str(s) for s in labels]
        ts = kw.get("fontsize", kw.get("size"))
        ts_pt = _coerce_fontsize_pt(ts) if ts is not None else None
        self._update(ticklabels=str_labels, tick_label_size=ts_pt)

    def minorticks_off(self) -> None:
        self._update(minor_ticks=False)

    def minorticks_on(self) -> None:
        self._update(minor_ticks=True)

    def update_normal(self, m: object) -> None:
        return None

    def __getattr__(self, name: str) -> object:
        return getattr(self._fallback, name)
