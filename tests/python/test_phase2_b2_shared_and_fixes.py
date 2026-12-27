"""Unit and regression tests for Phase 2 PR-B2 shared helpers, style dir, format(), and contour."""

from __future__ import annotations

import json

import numpy as np

import plotato as plt
from plotato._spec_tree import (
    find_axes_layout,
    find_axes_layout_and_bounds,
    find_axes_layout_with_host,
    find_axes_spec,
    find_axes_spec_with_host,
    iter_axes,
    iter_live_axes,
)


def test_spec_tree_walkers_cover_main_twins_panels_and_insets() -> None:
    """Ensure shared _spec_tree walkers visit main, twinx, twiny, panels, and insets uniformly."""
    fig, ax = plt.subplots()
    x = np.linspace(0.0, 10.0, 20)
    ax.plot(x, np.sin(x), label="main")

    ax_tx = ax.twinx()
    ax_tx.plot(x, np.cos(x) * 10.0, label="twinx")

    ax_ty = ax.twiny()
    ax_ty.plot(x * 2.0, np.sin(x), label="twiny")

    pan = ax.panel("right", width="20%")
    pan.plot([0.0, 1.0], [1.0, 2.0])

    ins = ax.inset([0.55, 0.55, 0.35, 0.35])
    ins.plot([0.0, 1.0], [0.0, 1.0])

    spec_doc = json.loads(fig._handle.spec_meta_json())
    layout_doc = json.loads(fig._handle.layout_json())

    expected_ids = {
        int(ax._id),
        int(ax_tx._id),
        int(ax_ty._id),
        int(pan._id),
        int(ins._id),
    }

    spec_ids = {int(entry["id"]) for entry, _, _ in iter_axes(spec_doc)}
    layout_ids = {int(entry["axes_id"]) for entry, _, _ in iter_axes(layout_doc)}
    live_ids = {int(a._id) for a in iter_live_axes(fig)}

    assert expected_ids <= spec_ids
    assert expected_ids <= layout_ids
    assert expected_ids <= live_ids

    # Spec lookup with host distinguishes twins from standalone panels/insets
    for target in (ax, ax_tx, ax_ty, pan, ins):
        found_spec = find_axes_spec(spec_doc, int(target._id))
        assert found_spec is not None and int(found_spec["id"]) == int(target._id)

        found_lay = find_axes_layout(
            layout_doc,
            int(target._id),
            normalize_twin_bounds=True,
            require_plot_box=True,
        )
        assert found_lay is not None
        assert "plot_box" in found_lay

        bounds_res = find_axes_layout_and_bounds(layout_doc, int(target._id))
        assert bounds_res is not None
        pb, xb, yb = bounds_res
        assert pb["width"] > 0 and pb["height"] > 0
        assert len(xb) == 2 and len(yb) == 2

    _, tx_host_spec, tx_kind = find_axes_spec_with_host(spec_doc, int(ax_tx._id))
    assert tx_host_spec is not None and int(tx_host_spec["id"]) == int(ax._id)
    assert tx_kind == "TwinX"

    _, ty_host_lay, ty_kind = find_axes_layout_with_host(layout_doc, int(ax_ty._id))
    assert ty_host_lay is not None and int(ty_host_lay["axes_id"]) == int(ax._id)
    assert ty_kind == "TwinY"

    _, pan_host_spec, pan_kind = find_axes_spec_with_host(spec_doc, int(pan._id))
    assert pan_host_spec is None and pan_kind is None
