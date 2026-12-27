"""Tests for declarative InteractiveSpec builders and ReactiveRuntime in Python."""

from __future__ import annotations

import json

import pytest

import plotato as plt


def test_figure_without_interactive_omits_key_and_exports_identically() -> None:
    fig_base, axs_base = plt.subplots(1, 2)
    axs_base[0].plot([0.0, 1.0, 2.0, 3.0], [0.5, 1.5, 1.0, 2.5], label="Signal")
    axs_base[1].scatter([0.0, 1.0, 2.0], [1.0, 2.0, 1.5], label="Points")
    axs_base[0].format(title="Left", xlabel="Time ($t$)", ylabel="Signal ($y$)")
    axs_base[1].format(title="Right", xlabel="Index ($i$)", ylabel="Value ($v$)")

    assert fig_base.interactive_spec() is None
    base_json = fig_base.to_spec_json()
    assert '"interactive"' not in base_json

    fig_inter, axs_inter = plt.subplots(1, 2)
    axs_inter[0].plot([0.0, 1.0, 2.0, 3.0], [0.5, 1.5, 1.0, 2.5], label="Signal")
    axs_inter[1].scatter([0.0, 1.0, 2.0], [1.0, 2.0, 1.5], label="Points")
    axs_inter[0].format(title="Left", xlabel="Time ($t$)", ylabel="Signal ($y$)")
    axs_inter[1].format(title="Right", xlabel="Index ($i$)", ylabel="Value ($v$)")

    fig_inter.add_slider("t", 0.0, 10.0, step=0.5, value=2.0, play=True, fps=30.0)
    fig_inter.add_toggle(
        "log_y", "Log Y", value=False, bind_scale=(axs_inter[0], "y", "log")
    )
    fig_inter.add_toggle(
        "show_pts", "Points", value=True, bind_series=(axs_inter[1], 0)
    )
    fig_inter.add_toggle(
        "grid", "Grid", value=True, bind_grid=[axs_inter[0], axs_inter[1]]
    )
    fig_inter.link_axes([axs_inter[0], axs_inter[1]], x=True, y=False)
    fig_inter.enable_brush(mode="lasso", linked=True, unselected_alpha=0.25)
    fig_inter.set_control_dock("bottom")

    inter = fig_inter.interactive_spec()
    assert inter is not None
    assert len(inter["controls"]) == 4
    assert len(inter["axis_links"]) == 1
    assert len(inter["brushes"]) == 1
    assert inter["layout"]["dock"] == "bottom"

    # Static publication SVG and PDF exports must be byte-for-byte identical.
    assert fig_inter.to_svg() == fig_base.to_svg()
    assert fig_inter.to_pdf() == fig_base.to_pdf()
    assert fig_inter.to_typst() == fig_base.to_typst()


def test_keyframes_slider_and_reactive_evaluation() -> None:
    fig, ax = plt.subplots(1, 1)
    ax.plot([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], label="Wave")

    frames = [
        {
            "at": 0.0,
            "series_deltas": [{"ax": ax, "series_index": 0, "y": [0.0, 1.0, 2.0]}],
            "axes_deltas": [{"ax": ax, "ylim": (0.0, 4.0), "title": "t=0"}],
        },
        {
            "at": 10.0,
            "series_deltas": [{"ax": ax, "series_index": 0, "y": [2.0, 5.0, 6.0]}],
            "axes_deltas": [{"ax": ax, "ylim": (0.0, 8.0), "title": "t=10"}],
        },
    ]
    fig.add_keyframes("sim", frames, slider="t", interpolate=True, lock_bounds=True)

    tier, spec_json, touched = fig._handle.evaluate_reactive_param("t", "5.0")
    assert tier == "data_only_layout_invariant"
    assert touched == [0]
    spec = json.loads(spec_json)
    line_y = spec["axes"][0]["series"][0]["Line"]["y"]
    assert line_y == pytest.approx([1.0, 3.0, 4.0])
    assert spec["axes"][0]["config"]["ylim"] == pytest.approx([0.0, 6.0])


def test_camera_dropdown_and_linked_cameras_on_3d_subplots() -> None:
    fig, axs = plt.subplots(1, 2, proj="3d")
    axs[0].plot3d([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    axs[1].plot3d([0.0, 1.0], [1.0, 0.0], [0.0, 1.0])

    fig.link_cameras([axs[0], axs[1]], sync_distance=True, sync_fov=True)
    fig.add_dropdown(
        "view",
        ["Iso", "Top"],
        selected="Iso",
        bind_camera=(
            axs[0],
            {
                "Iso": {"elev_deg": 30.0, "azim_deg": -45.0, "distance": 2.6},
                "Top": {
                    "elev_deg": 89.0,
                    "azim_deg": 0.0,
                    "distance": 3.0,
                    "orthographic": True,
                },
            },
        ),
    )

    tier, spec_json, touched = fig._handle.evaluate_reactive_param("view", '"Top"')
    assert tier == "uniform_view_only"
    assert touched == [0]
    spec = json.loads(spec_json)
    cam = spec["axes"][0]["projection"]["ThreeD"]
    assert cam["elev_deg"] == pytest.approx(89.0)
    assert cam["orthographic"] is True


def test_callbacks_and_validation_errors() -> None:
    fig, ax = plt.subplots(1, 1)
    ax.plot([0.0, 1.0], [1.0, 2.0])

    seen: list[object] = []
    fig.add_slider("freq", 1.0, 5.0, on_change=lambda v: seen.append(v))
    fig.enable_brush(on_select=lambda sel: seen.append(sel))
    assert "freq" in fig._control_callbacks
    assert "brush_0" in fig._selection_callbacks

    inter = fig.interactive_spec()
    assert inter is not None
    assert inter["controls"][0]["host_callback"] is True
    assert inter["brushes"][0]["host_callback"] is True

    # Invalid slider bounds rejected cleanly without mutating figure
    with pytest.raises(ValueError):
        fig.add_slider("bad", 10.0, 2.0)

    # Duplicate slider id rejected
    with pytest.raises(ValueError):
        fig.add_slider("freq", 1.0, 5.0)

    # Linking cameras on 2D axes rejected
    fig2, axs2 = plt.subplots(1, 2)
    with pytest.raises(ValueError):
        fig2.link_cameras([axs2[0], axs2[1]])
