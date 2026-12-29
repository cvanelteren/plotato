"""Wave 2 behavioral coverage tests for figure guide layout, queues, and legend proxies/builders."""

from __future__ import annotations

import json
from collections.abc import Iterator

import numpy as np
import pytest

import plotato as plt
from plotato._legends_entry_builders import _normalize_scalar
from plotato._legends_proxies import (
    _entry_to_mpl_handle,
    _legend_proxy_for,
    _legend_ref_for,
)
from plotato._legends_registry import (
    _copy_text_colors,
    _effective_labelcolor,
    _entry_tokens,
    _forget_cleared_axes,
    _is_geometry_spec,
    _labelcolor_item_colors,
    _parse_labelcolor,
    _token_axes_id,
)
from plotato.legends import LegendEntry, catlegend, entrylegend, numlegend
from plotato.scales import BoundaryNorm, DivergingNorm, LogNorm


@pytest.fixture(autouse=True)
def _restore_current_figure() -> Iterator[None]:
    """Restore Plotato's active current-figure pointer around every Wave 2 test."""
    import importlib

    fig_mod = importlib.import_module("plotato.figure")
    prev = fig_mod._CURRENT_FIGURE
    try:
        yield
    finally:
        fig_mod._CURRENT_FIGURE = prev


def test_figure_guides_layout_abc_mosaic_geo_sharing_panels_and_insets() -> None:
    # 1. Per-axes abc deduplication across multiple axes
    fig_abc, axs_abc = plt.subplots(ncols=2, refwidth=2.4)
    for ax in axs_abc:
        ax.plot([0.0, 1.0], [0.0, 1.0])
        ax.format(abc="a.")
    svg_abc = fig_abc.to_svg()
    assert "a." in svg_abc and "b." in svg_abc

    # 2. Mosaic out-of-row-major order with figure-level abc + heterogeneous rowspan ylabel preservation
    fig_mos, axs_mos = plt.subplots(
        [[2, 1, 4], [2, 3, 5]],
        refwidth=1.8,
        share="all",
        span=False,
    )
    fig_mos.format(abc="A.", abcloc="ul")
    for idx, ax in enumerate(axs_mos):
        ax.plot([0.0, 2.0], [0.0, float(idx + 1)])
        ax.format(xlabel="Shared X", ylabel=f"Y{idx}")
    svg_mos = fig_mos.to_svg()
    assert "A." in svg_mos and "B." in svg_mos and "Shared X" in svg_mos

    # 3. Top x-tick sharing & right y-tick sharing masks on multi-axes grid
    fig_tr, axs_tr = plt.subplots(nrows=2, ncols=2, refwidth=2.0, share="all")
    for ax in axs_tr:
        ax.plot([0.0, 5.0], [0.0, 5.0])
        ax.format(xtickloc="top", ytickloc="right", xlabel="TopX", ylabel="RightY")
    svg_tr = fig_tr.to_svg()
    assert "TopX" in svg_tr and "RightY" in svg_tr

    # 4. Geo multi-axes with zoomed rectilinear lonlim/latlim, coast without land, and right panel handoff
    fig_geo, axs_geo = plt.subplots(
        nrows=2, ncols=2, proj="pcarree", refwidth=2.2, share="all"
    )
    for ax in axs_geo:
        ax.format(
            coast=True,
            lonlim=(-20.0, 40.0),
            latlim=(10.0, 60.0),
            lonlabels="b",
            latlabels="r",
        )
    rp = axs_geo[0, 1].panel("r", width="0.7in", share=True)
    rp.plot([1.0, 2.0], [20.0, 50.0])
    svg_geo = fig_geo.to_svg()
    assert "<path" in svg_geo

    # 5. Unshared left/bottom panels clearance for host ylabel/xlabel + overhanging inset expansion
    fig_pan, ax_pan = plt.subplots(refwidth=2.8)
    ax_pan.plot([0.0, 4.0], [0.0, 4.0])
    ax_pan.format(xlabel="Host X", ylabel="Host Y")
    lp = ax_pan.panel("l", width="0.6in", space="0.1in", share=False)
    lp.plot([0.0, 1.0], [0.0, 1.0])
    bp = ax_pan.panel("b", width="0.6in", space="0.1in", share=False)
    bp.plot([0.0, 1.0], [0.0, 1.0])
    ins = ax_pan.inset((-0.2, -0.15, 1.35, 1.3), zoom=False)
    ins.plot([0.0, 1.0], [1.0, 0.0])
    svg_pan = fig_pan.to_svg()
    assert "Host X" in svg_pan and "Host Y" in svg_pan


def test_figure_guides_queue_spans_1d_colorbar_and_queued_legend_merges() -> None:
    fig, axs = plt.subplots(nrows=2, ncols=2, refwidth=2.2)
    x = np.linspace(0.0, 4.0, 20)
    for idx, ax in enumerate(axs):
        ax.plot(x, np.sin(x + idx), label=f"L{idx}")

    # _resolve_guide_target variants: AxesGrid, sequence, single Axes, 4-tuple span, 2-tuple span, row/col, invalid
    assert fig._resolve_guide_target(ax=axs)[0] == "span"
    assert fig._resolve_guide_target(ax=[axs[0, 0]])[0] == "axes"
    assert fig._resolve_guide_target(ax=[axs[0, 0], axs[1, 1]]) == (
        "span",
        None,
        0,
        1,
        0,
        1,
    )
    assert fig._resolve_guide_target(span=axs[0, 0]) == (
        "axes",
        axs[0, 0]._id,
        None,
        None,
        None,
        None,
    )
    assert fig._resolve_guide_target(span=(0, 1, 0, 1)) == ("span", None, 0, 1, 0, 1)
    assert fig._resolve_guide_target(span=(0, (0, 1))) == ("span", None, 0, 0, 0, 1)
    assert fig._resolve_guide_target(rows=1, cols=(1, 2), one_based=True) == (
        "span",
        None,
        0,
        0,
        0,
        1,
    )
    with pytest.raises(ValueError, match="empty"):
        fig._resolve_guide_target(ax=[])
    with pytest.raises(ValueError, match="unknown axes id"):
        fig._resolve_guide_target(ax=[axs[0, 0], 99999])
    with pytest.raises(ValueError, match="invalid span"):
        fig._resolve_guide_target(span=(0, 1, 2))

    # Queued legend with auto-collect + explicit entries + text_color override + bottom wrap ncols
    fig.legend(loc="b", row=1, queue=True, labelcolor=["#2563eb", "#dc2626"])
    fig.legend(
        handles=[LegendEntry(f"Extra{i}", color="#0f766e") for i in range(6)],
        loc="b",
        row=1,
        queue=True,
        labelcolor="#111827",
    )
    # Queued colorbar merges (min/max expansion + explicit bounds + explicit cmap)
    z = np.arange(9, dtype=np.float64).reshape(3, 3)
    m0 = axs[0, 0].imshow(z, vmin=0.0, vmax=5.0)
    m1 = axs[0, 1].imshow(z, vmin=-2.0, vmax=10.0)
    cb_q1 = fig.colorbar(m0, loc="r", row=1, queue=True)
    cb_q2 = fig.colorbar(m1, loc="r", row=1, queue=False, cmap="plasma", label="Merged")
    assert cb_q1 is not None and cb_q2 is not None

    # 1D on-the-fly colorbar queue (many series -> inset and outer step ticks, named vs unlabeled)
    fig_1d, axs_1d = plt.subplots(ncols=2, refwidth=2.6)
    for k in range(8):
        axs_1d[0].plot([0.0, 1.0], [k, k + 1], colorbar="r")
    for k in range(8):
        axs_1d[1].plot([0.0, 1.0], [k, k + 1], label=f"S{k}", colorbar="ur")
    svg_1d = fig_1d.to_svg()
    assert "S0" in svg_1d and "S7" in svg_1d
    assert "Merged" in fig.to_svg()


def test_legends_proxies_registry_and_entry_builders() -> None:
    # _legends_registry helpers
    assert _is_geometry_spec("hexagon") is True
    assert _is_geometry_spec("country:AU") is True
    assert _is_geometry_spec("plain_label") is False
    assert _parse_labelcolor(None) is None
    assert _parse_labelcolor("none") is None
    assert _parse_labelcolor("linecolor") == ("linecolor",)
    assert _parse_labelcolor("mfc") == ("mfc",)
    assert _parse_labelcolor("mec") == ("mec",)
    assert _parse_labelcolor((0.2, 0.4, 0.6)) == ("single", "#336699")
    assert _parse_labelcolor(np.array([0.0, 0.5, 1.0])) == ("single", "#0080ff")
    assert _parse_labelcolor(["#ff0000", (0.0, 1.0, 0.0)]) == (
        "seq",
        ["#ff0000", "#00ff00"],
    )
    assert _parse_labelcolor([]) is None
    with pytest.raises(ValueError, match="Invalid labelcolor"):
        _parse_labelcolor(b"red")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="0-D array"):
        _parse_labelcolor(np.array(1.0))  # type: ignore[arg-type]

    assert _labelcolor_item_colors(
        ("seq", ["#111111", "#222222"]), {"labels": ["a", "b", "c"]}
    ) == [
        "#111111",
        "#222222",
        "#111111",
    ]
    assert _labelcolor_item_colors(
        ("mfc",), {"labels": ["a"], "entry_markerfacecolors": ["#123456"]}
    ) == ["#123456"]
    assert _labelcolor_item_colors(
        ("mec",), {"labels": ["a"], "entry_edgecolors": ["#654321"]}
    ) == ["#654321"]
    assert _labelcolor_item_colors(("linecolor",), {"labels": []}) == []

    tc_copy = _copy_text_colors(
        {
            "label": "#111",
            "title": "#222",
            "spec": ("seq", ["#aaa"]),
            "items": {"k": "#bbb"},
        }
    )
    assert tc_copy["spec"] == ("seq", ["#aaa"])
    assert _copy_text_colors(None) is None

    toks = _entry_tokens({"labels": ["A", "A", "B"], "order": [1, 0, 2]})
    assert len(toks) == 3
    assert _token_axes_id("s:3:0") == 3
    assert _token_axes_id("p:bad") is None
    assert _token_axes_id("q:1") is None

    # rc labelcolor fallback via _effective_labelcolor
    with plt.rc.context({"legend.labelcolor": "#1d4ed8"}):
        assert _effective_labelcolor(None) == ("single", "#1d4ed8")
    with plt.rc.context({"text.color": "#dc2626"}):
        assert _effective_labelcolor(None) == ("single", "#dc2626")

    # Live _LegendRef & _LegendProxy on queued and emitted legends, plus cla() invalidation and remove()
    fig, ax = plt.subplots(refwidth=3.0)
    ax.plot([0.0, 1.0], [0.0, 1.0], color="#2563eb", label="First")
    ax.plot([0.0, 1.0], [1.0, 0.0], color="#dc2626", label="Second")
    ax.legend(loc="ur", title="QueuedTitle", queue=True)
    ref_q = _legend_ref_for(ax)
    assert ref_q is not None and ref_q.is_queued() is True and ref_q.is_alive() is True
    assert ref_q.set_text_color("#0f766e", is_title=True) is True
    assert ref_q.set_text_color("#1d4ed8", item_index=0) is True
    with pytest.raises(IndexError):
        ref_q.set_text_color("#1d4ed8", item_index=99)
    prox_q = _legend_proxy_for(ax)
    assert prox_q is not None
    texts_q = prox_q.get_texts()
    assert len(texts_q) == 2
    texts_q[1].set_color("#9333ea")
    title_q = prox_q.get_title()
    assert title_q.get_text() == "QueuedTitle"
    title_q.set_color("#b91c1c")

    # Flush queued legend via to_svg(), then mutate emitted legend texts and remove()
    svg_flushed = fig.to_svg()
    assert "QueuedTitle" in svg_flushed and "First" in svg_flushed
    assert ref_q.is_queued() is False
    texts_live = prox_q.get_texts()
    texts_live[0].set_color("#15803d")
    assert len(prox_q.get_lines()) + len(prox_q.get_patches()) == 2
    prox_q.remove()
    assert ref_q.is_alive() is False
    assert ref_q.set_text_color("#000000") is False
    assert ref_q.set_entry_color(("eid", 0), "#000000") is False

    # _entry_to_mpl_handle for patch and marker entries
    h_patch = _entry_to_mpl_handle(
        LegendEntry("P", color="#2563eb", edgecolor="#0f172a", kind="patch")
    )
    h_mk = _entry_to_mpl_handle(
        LegendEntry("M", color="#dc2626", marker="o", kind="marker")
    )
    assert hasattr(h_patch, "get_facecolor")
    assert not hasattr(h_mk, "get_facecolor")

    # entrylegend / catlegend / numlegend branches + _normalize_scalar
    assert _normalize_scalar(float("nan"), 0.0, 1.0) == 0.0
    assert _normalize_scalar(
        10.0, 1.0, 100.0, norm=LogNorm(1.0, 100.0)
    ) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="strictly positive"):
        _normalize_scalar(-1.0, 1.0, 100.0, norm=LogNorm(1.0, 100.0))
    assert _normalize_scalar(
        0.0, -2.0, 4.0, norm=DivergingNorm(vcenter=0.0, vmin=-2.0, vmax=4.0)
    ) == pytest.approx(0.5)
    assert _normalize_scalar(
        2.0, -2.0, 4.0, norm=DivergingNorm(vcenter=0.0, vmin=-2.0, vmax=4.0)
    ) == pytest.approx(0.75)
    bn = BoundaryNorm([0.0, 1.0, 2.0, 3.0])
    assert _normalize_scalar(-1.0, 0.0, 3.0, norm=bn) == pytest.approx(0.0)
    assert _normalize_scalar(1.5, 0.0, 3.0, norm=bn) == pytest.approx(0.5)
    assert _normalize_scalar(5.0, 0.0, 3.0, norm=bn) == pytest.approx(1.0)
    assert _normalize_scalar(0.5, 0.0, 1.0, norm=lambda v: v * 0.5) == pytest.approx(
        0.25
    )

    fig_b, ax_b = plt.subplots(refwidth=2.8)
    ax_b.plot([0.0, 1.0], [0.0, 1.0])
    with pytest.raises(TypeError, match="unexpected keyword"):
        entrylegend(ax_b, [("A", "#2563eb")], bogus_opt=True)
    ents_only, lbls_only = entrylegend(ax_b, [("A", "#2563eb")], add=False)
    assert lbls_only == ["A"] and len(ents_only) == 1

    # catlegend with dict labels, dict colors, per-label styles, line=True
    cat_p = catlegend(
        ax_b,
        {"Cat1": "#2563eb", "Cat2": "#dc2626"},
        colors={"Cat1": "#16a34a"},
        line=True,
        handle_kw={
            "mec": ["#000000", "#333333"],
            "mfc": ["#2563eb", "#dc2626"],
            "linewidth": [1.5, 2.5],
        },
        labelcolor="linecolor",
    )
    assert len(cat_p.get_texts()) == 2

    # numlegend with LogNorm auto-sampling, BoundaryNorm auto-sampling, and mismatched labels error
    nl_ents, nl_lbls = numlegend(
        ax_b, cmap="viridis", norm=LogNorm(1.0, 100.0), n=3, add=False
    )
    assert len(nl_ents) == 3 and len(nl_lbls) == 3
    bn_ents, _ = numlegend(ax_b, cmap="plasma", norm=bn, add=False)
    assert len(bn_ents) == 4
    with pytest.raises(ValueError, match="labels length"):
        numlegend(ax_b, [1.0, 2.0], labels=["only_one"])

    # _forget_cleared_axes cleans queued slot tokens
    _forget_cleared_axes(fig, [ax._id])
    assert json.loads(fig_b._handle.to_json())["guides"]
