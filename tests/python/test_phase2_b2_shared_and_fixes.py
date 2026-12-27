"""Unit and regression tests for Phase 2 PR-B2 shared helpers, style dir, format(), and contour."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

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


def test_use_style_discovers_json_files_env_dir_and_xdg_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """use_style() loads explicit JSON paths, $PLOTATO_STYLE_DIR, and XDG styles dirs generically."""
    env_dir = tmp_path / "env_styles"
    xdg_home = tmp_path / "xdg_cfg"
    xdg_styles = xdg_home / "plotato" / "styles"
    env_dir.mkdir(parents=True)
    xdg_styles.mkdir(parents=True)

    # 1. Explicit JSON path with nested `rc` sub-dict
    direct_json = tmp_path / "custom_direct.json"
    direct_json.write_text(
        json.dumps({"name": "custom_direct", "rc": {"font.size": 11.5, "grid": True}}),
        encoding="utf-8",
    )
    plt.use_style(direct_json)
    assert float(plt.rc["font.size"]) == 11.5
    assert plt.rc["grid"] is True

    # 2. Explicit string path with top-level rc keys
    top_json = tmp_path / "top_level.json"
    top_json.write_text(
        json.dumps({"font.size": 13.0, "theme": "dark"}), encoding="utf-8"
    )
    theme_out = plt.use_style(str(top_json))
    assert theme_out == "dark"
    assert float(plt.rc["font.size"]) == 13.0

    # 3. Discovery via $XDG_CONFIG_HOME/plotato/styles/<name>.json
    (xdg_styles / "clean_paper.json").write_text(
        json.dumps({"rc": {"font.size": 8.5, "axes.linewidth": 0.75}}),
        encoding="utf-8",
    )
    monkeypatch.delenv("PLOTATO_STYLE_DIR", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_home))
    plt.use_style("clean_paper")
    assert float(plt.rc["font.size"]) == 8.5
    assert float(plt.rc["axes.linewidth"]) == 0.75

    # 4. $PLOTATO_STYLE_DIR takes precedence over XDG directory
    (env_dir / "clean_paper.json").write_text(
        json.dumps({"rc": {"font.size": 10.25}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("PLOTATO_STYLE_DIR", str(env_dir))
    plt.use_style("clean_paper")
    assert float(plt.rc["font.size"]) == 10.25

    # 5. Sequence mixing built-in theme, discovered style name, and dict override
    plt.use_style(["publication", "clean_paper", {"grid": False}])
    assert plt.rc["theme"] == "publication"
    assert float(plt.rc["font.size"]) == 10.25
    assert plt.rc["grid"] is False

    # 6. Built-in theme fallback when no matching JSON exists
    assert plt.use_style("dark") == "dark"
    assert plt.rc["theme"] == "dark"

    # 7. Missing explicit Path raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Style file not found"):
        plt.use_style(tmp_path / "missing_style.json")
