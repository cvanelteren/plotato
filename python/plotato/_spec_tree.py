"""Shared axes-tree walkers for Plotato FigureSpec JSON, LayoutResult JSON, and live Axes."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost
    from .figure import Figure


def iter_axes(
    doc: Mapping[str, Any],
) -> Iterator[tuple[dict[str, Any], dict[str, Any] | None, str | None]]:
    """Yield ``(entry, host, twin_kind)`` for every axes node in a spec or layout dict.

    Traverses top-level ``axes``, ``twin_x``, ``twin_y``, ``extra_twins``,
    ``secondary_axes``, ``panels`` (``wrapper["axes"]``), and ``insets``
    (``wrapper["axes"]``) recursively.
    """

    def _walk(
        entry: object,
        host: dict[str, object] | None = None,
        twin_kind: str | None = None,
    ) -> Iterator[tuple[dict[str, object], dict[str, object] | None, str | None]]:
        if not isinstance(entry, dict):
            return
        yield entry, host, twin_kind
        for tw_key, default_kind in (("twin_x", "TwinX"), ("twin_y", "TwinY")):
            tw = entry.get(tw_key)
            if isinstance(tw, dict):
                yield from _walk(tw, entry, str(tw.get("kind") or default_kind))
        for tw in entry.get("extra_twins") or ():
            if isinstance(tw, dict):
                yield from _walk(tw, entry, str(tw.get("kind") or "TwinX"))
        for sec in entry.get("secondary_axes") or ():
            if isinstance(sec, dict):
                yield from _walk(sec, entry, str(sec.get("kind") or "Secondary"))
        for container_key in ("panels", "insets"):
            for wrapper in entry.get(container_key) or ():
                if isinstance(wrapper, dict):
                    sub = wrapper.get("axes", wrapper)
                    if isinstance(sub, dict):
                        yield from _walk(sub, None, None)

    for ax_item in doc.get("axes") or ():
        if isinstance(ax_item, dict):
            yield from _walk(ax_item, None, None)


def find_axes_spec_with_host(
    spec_doc: Mapping[str, Any],
    axes_id: int,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
    """Locate ``(ax_spec, host_spec, twin_kind)`` for ``axes_id`` in a ``FigureSpec`` dict."""
    target = int(axes_id)
    for entry, host, twin_kind in iter_axes(spec_doc):
        raw_id = entry.get("id", entry.get("axes_id", -1))
        if raw_id is not None and int(raw_id) == target:
            return entry, host, twin_kind
    return None, None, None


def find_axes_spec(
    spec_doc: Mapping[str, object],
    axes_id: int,
) -> dict[str, Any] | None:
    """Locate the serialized ``AxesSpec`` dict for ``axes_id`` (including twins, panels, insets)."""
    entry, _, _ = find_axes_spec_with_host(spec_doc, axes_id)
    return entry


def _normalize_twin_layout(
    host: Mapping[str, object],
    twin: Mapping[str, object],
    default_kind: str,
) -> dict[str, object]:
    """Build an ``AxesLayout``-compatible dict for a ``TwinAxisLayout`` entry."""
    if twin.get("x_bounds") is not None and twin.get("y_bounds") is not None:
        out = dict(twin)
        if out.get("plot_box") is None and host.get("plot_box") is not None:
            out["plot_box"] = host["plot_box"]
        return out

    kind_raw = str(twin.get("kind") or default_kind).strip().lower()
    side_raw = str(twin.get("side") or "").strip().lower()
    is_twin_y = kind_raw in ("twiny", "twin_y", "y") or (
        kind_raw == "" and side_raw in ("top", "bottom")
    )
    twin_bounds = twin.get("bounds")
    host_xb = host.get("x_bounds")
    host_yb = host.get("y_bounds")
    if is_twin_y:
        xb = twin_bounds if twin_bounds is not None else host_xb
        yb = host_yb
    else:
        xb = host_xb
        yb = twin_bounds if twin_bounds is not None else host_yb
    out = dict(twin)
    out["axes_id"] = twin.get("axes_id")
    out["plot_box"] = twin.get("plot_box") or host.get("plot_box")
    out["x_bounds"] = xb
    out["y_bounds"] = yb
    return out


def find_axes_layout_with_host(
    layout_doc: Mapping[str, Any],
    axes_id: int,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
    """Locate ``(ax_layout, host_layout, twin_kind)`` for ``axes_id`` in a ``LayoutResult`` dict."""
    target = int(axes_id)
    for entry, host, twin_kind in iter_axes(layout_doc):
        raw_id = entry.get("axes_id", -1)
        if raw_id is not None and int(raw_id) == target:
            return entry, host, twin_kind
    return None, None, None


def find_axes_layout(
    layout_doc: Mapping[str, object],
    axes_id: int,
    *,
    inherit_host_plot_box: bool = False,
    normalize_twin_bounds: bool = False,
    require_plot_box: bool = False,
) -> dict[str, Any] | None:
    """Locate the layout entry for ``axes_id`` across top-level axes, twins, panels, and insets."""
    entry, host, twin_kind = find_axes_layout_with_host(layout_doc, axes_id)
    if entry is None:
        return None
    if host is not None and normalize_twin_bounds:
        entry = _normalize_twin_layout(host, entry, twin_kind or "TwinX")
    elif host is not None and inherit_host_plot_box:
        if not isinstance(entry.get("plot_box"), Mapping) and isinstance(
            host.get("plot_box"), Mapping
        ):
            merged = dict(entry)
            merged["plot_box"] = host["plot_box"]
            entry = merged
    if require_plot_box and not isinstance(entry.get("plot_box"), Mapping):
        return None
    return entry


def find_axes_layout_and_bounds(
    layout_doc: Mapping[str, object],
    axes_id: int,
) -> tuple[Mapping[str, Any], Sequence[float], Sequence[float]] | None:
    """Locate ``(plot_box, x_bounds, y_bounds)`` for ``axes_id`` including twins, panels, and insets."""
    entry = find_axes_layout(
        layout_doc,
        axes_id,
        normalize_twin_bounds=True,
        require_plot_box=True,
    )
    if entry is None:
        return None
    pb = entry.get("plot_box")
    if not isinstance(pb, Mapping):
        return None
    raw_xb = entry.get("x_bounds")
    raw_yb = entry.get("y_bounds")
    xb: Sequence[float] = (
        raw_xb if isinstance(raw_xb, Sequence) and len(raw_xb) == 2 else (0.0, 1.0)
    )
    yb: Sequence[float] = (
        raw_yb if isinstance(raw_yb, Sequence) and len(raw_yb) == 2 else (0.0, 1.0)
    )
    return pb, xb, yb


_DEFAULT_EXTRA_FIG_AXES_ATTRS: tuple[str, ...] = (
    "_fancy_arrow_axes",
    "_custom_arrow_axes",
    "_transformed_patch_axes",
    "_blended_annotation_axes",
)


def iter_live_axes(
    fig: Figure | _FigureMixinHost,
    *,
    extra_fig_attrs: Sequence[str] = _DEFAULT_EXTRA_FIG_AXES_ATTRS,
    match_handle: bool = False,
) -> list[Any]:
    """Collect all unique live Python ``Axes`` handles attached to ``fig``.

    Recursively visits ``_axes``, ``_panel_dict``, ``_insets``, ``_panels``,
    ``_twins``, ``_twin_axes``, ``_extra_twins``, and optional figure-level
    tracking lists.
    """
    fig_handle = getattr(fig, "_handle", None)
    if match_handle and fig_handle is None:
        return []
    out: list[object] = []
    seen: set[int] = set()

    def _visit(ax_obj: object) -> None:
        if ax_obj is None or id(ax_obj) in seen:
            return
        if match_handle and getattr(ax_obj, "_handle", None) is not fig_handle:
            return
        seen.add(id(ax_obj))
        out.append(ax_obj)
        pdict = getattr(ax_obj, "_panel_dict", None)
        if isinstance(pdict, dict):
            for plist in pdict.values():
                for pax in plist:
                    _visit(pax)
        for child_attr in (
            "_insets",
            "_panels",
            "_twins",
            "_twin_axes",
            "_extra_twins",
        ):
            children = getattr(ax_obj, child_attr, None)
            if isinstance(children, (list, tuple)):
                for ch in children:
                    _visit(ch)

    for ax in getattr(fig, "_axes", None) or ():
        _visit(ax)
    for attr in extra_fig_attrs:
        for ax in getattr(fig, attr, None) or ():
            _visit(ax)
    return out
