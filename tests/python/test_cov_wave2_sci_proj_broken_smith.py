"""Wave 2 behavioral coverage tests for broken axes and Smith chart transforms."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator

import numpy as np
import pytest

import plotato as plt
from plotato.sci_proj import (
    AxisSegment,
    broken_axes,
    gamma_to_z,
    smith_grid,
    vswr_from_gamma,
    y_to_gamma,
    z_to_gamma,
)
from plotato.sci_proj._broken_axis_segments import (
    _compute_inset_rects,
    _expand_step_runs,
    _hue_group_masks,
    _normalize_ratios,
    _normalize_step_mode,
    _normalize_y_segments_top_to_bottom,
    _parse_gap_fraction,
    _parse_segments,
    _resolve_slash_font_size,
    _resolve_slash_size,
)
from plotato.sci_proj._smith_transforms import (
    _coerce_complex_or_real_1d,
    _coerce_optional_float_seq,
    _coerce_real_1d,
    _extract_impedance_pair,
    _format_freq,
    _normalize_linestyle,
    _normalize_marker,
    _resolve_frequency_annotations,
)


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


def test_broken_axis_segments_parsing_steps_gaps_and_ratios() -> None:
    seg = AxisSegment(10.0, 0.0, weight=2.0)
    assert seg.is_descending is True
    assert seg.bounds == (0.0, 10.0)
    assert seg.midpoint == pytest.approx(5.0)
    assert seg.span == pytest.approx(10.0)
    assert seg.contains(5.0) is True
    assert seg.contains(float("nan")) is False
    assert seg.to_rust_tuple() == (10.0, 0.0, 2.0)

    with pytest.raises(ValueError, match="finite"):
        AxisSegment(0.0, float("inf"))
    with pytest.raises(TypeError, match="not bool"):
        AxisSegment(0.0, 1.0, weight=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite and > 0"):
        AxisSegment(0.0, 1.0, weight=0.0)

    # _parse_segments variants and errors
    parsed_arr, has_dt = _parse_segments(
        np.array([[0.0, 10.0], [90.0, 100.0]]), name="xlims"
    )
    assert parsed_arr is not None and len(parsed_arr) == 2 and has_dt is False
    parsed_map, _ = _parse_segments(
        [{"lo": 0.0, "hi": 5.0, "weight": 1.5}, (10.0, 20.0, 2.0)], name="xlims"
    )
    assert parsed_map is not None and parsed_map[0].weight == pytest.approx(1.5)
    parsed_dt, has_dt2 = _parse_segments(
        [
            (dt.datetime(2025, 1, 1), dt.datetime(2025, 1, 5)),
            (dt.datetime(2025, 3, 1), dt.datetime(2025, 3, 5)),
        ],
        name="xlims",
    )
    assert parsed_dt is not None and has_dt2 is True

    with pytest.raises(TypeError, match="sequence of"):
        _parse_segments("bad", name="xlims")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape"):
        _parse_segments(np.zeros((2, 4)), name="xlims")
    with pytest.raises(ValueError, match="at least one"):
        _parse_segments([], name="xlims")
    with pytest.raises(ValueError, match="flat sequence"):
        _parse_segments([0.0, 10.0], name="xlims")
    with pytest.raises(ValueError, match="'lo' and 'hi'"):
        _parse_segments([{"lo": 0.0}], name="xlims")
    with pytest.raises(ValueError, match="Invalid segment"):
        _parse_segments([(0.0,)], name="xlims")
    with pytest.raises(ValueError, match="Invalid segment"):
        _parse_segments([123], name="xlims")  # type: ignore[list-item]
    with pytest.raises(TypeError, match="not bool"):
        _parse_segments([(True, 10.0)], name="xlims")

    # Y-segment top-to-bottom normalization
    asc = [AxisSegment(0.0, 10.0), AxisSegment(50.0, 60.0)]
    norm_y = _normalize_y_segments_top_to_bottom(asc)
    assert norm_y is not None and norm_y[0].lo == 50.0

    # Step modes and expansion (pre, post, mid, none, invalid, NaN split)
    assert _normalize_step_mode("steps-pre") == "pre"
    assert _normalize_step_mode("steps") == "post"
    assert _normalize_step_mode("steps-mid") == "mid"
    assert _normalize_step_mode("none") is None
    with pytest.raises(ValueError, match="step must be"):
        _normalize_step_mode("zigzag")

    x_st = np.array([0.0, 1.0, np.nan, 2.0, 3.0])
    y_st = np.array([1.0, 2.0, np.nan, 3.0, 4.0])
    v_st = np.isfinite(x_st) & np.isfinite(y_st)
    for mode in ("pre", "post", "mid", "none"):
        ex, ey = _expand_step_runs(x_st, y_st, valid=v_st, mode=mode)
        assert ex.size == ey.size and ex.size >= 4
    ex_empty, _ = _expand_step_runs(
        x_st, y_st, valid=np.zeros(5, dtype=bool), mode="pre"
    )
    assert ex_empty.size == 0

    # Hue masks with NaN
    masks = _hue_group_masks(np.array([1.0, np.nan, 1.0, np.nan], dtype=object))
    assert len(masks) == 2

    # Slash size, font size, gap fractions, ratios, inset rects
    assert _resolve_slash_size(None, None) == 0.0
    assert _resolve_slash_size(0.02, None) == pytest.approx(0.02)
    with pytest.raises(TypeError):
        _resolve_slash_size(True, None)
    with pytest.raises(ValueError):
        _resolve_slash_size(-1.0, None)
    assert _resolve_slash_font_size(0.0) is None
    assert _resolve_slash_font_size(0.02) == pytest.approx(9.0)
    assert _resolve_slash_font_size(12.0) == pytest.approx(12.0)

    assert _parse_gap_fraction(None, name="wspace", n_segs=2) == pytest.approx(0.05)
    assert _parse_gap_fraction("8%", name="wspace", n_segs=2) == pytest.approx(0.08)
    assert _parse_gap_fraction("0.1", name="wspace", n_segs=2) == pytest.approx(0.1)
    with pytest.raises(TypeError):
        _parse_gap_fraction(True, name="wspace", n_segs=2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="percentage"):
        _parse_gap_fraction("bad%", name="wspace", n_segs=2)
    with pytest.raises(ValueError, match="physical spacing"):
        _parse_gap_fraction("6pt", name="wspace", n_segs=2)
    with pytest.raises(ValueError, match="Could not parse"):
        _parse_gap_fraction("abc", name="wspace", n_segs=2)
    with pytest.raises(ValueError, match="in \\[0, 1\\)"):
        _parse_gap_fraction(1.2, name="wspace", n_segs=2)

    assert _normalize_ratios([1.0, 3.0], 2, name="ratios") == pytest.approx(
        [0.25, 0.75]
    )
    with pytest.raises(TypeError):
        _normalize_ratios("12", 2, name="ratios")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="length"):
        _normalize_ratios([1.0], 2, name="ratios")
    with pytest.raises(TypeError):
        _normalize_ratios([True, 1.0], 2, name="ratios")
    with pytest.raises(ValueError, match="> 0"):
        _normalize_ratios([0.0, 1.0], 2, name="ratios")

    rects, cw, rh = _compute_inset_rects([0.4, 0.6], [0.5, 0.5], gap_x=0.05, gap_y=0.05)
    assert len(rects) == 2 and len(rects[0]) == 2 and sum(cw) < 1.0 and sum(rh) < 1.0


def test_broken_axis_plot_multiarg_2d_step_markers_negpos_and_embedded() -> None:
    bax = broken_axes(xlims=[(0.0, 10.0), (90.0, 100.0)], refwidth=4.0)
    t = np.concatenate([np.linspace(0.0, 10.0, 20), np.linspace(90.0, 100.0, 20)])
    y1 = np.sin(t)
    y2 = np.cos(t)

    # Multi-positional args (>3) with format strings + sequence labels
    hs_multi = bax.plot(t, y1, "b-", t, y2, "r--", label=["Sin", "Cos"], legend=True)
    assert len(hs_multi) == 2

    # 2D y with 2D x, marker-only (linestyle="none"), step="mid", negpos=True
    x2 = np.column_stack([t, t])
    y2d = np.column_stack([y1 * 0.5, y2 * 0.5])
    hs_2d = bax.plot(x2, y2d, label=["C1", "C2"])
    assert len(hs_2d) == 2

    bax.plot(t, y1, linestyle="none", marker="o", markersize=4.0, label="PtsOnly")
    bax.plot(t, y2, step="mid", marker="s", label="StepMk")
    bax.plot(t, y1, negpos=True, poscolor="#16a34a", negcolor="#dc2626", label="NP")

    # Series outside segments still registers legend swatch cleanly
    bax.plot([40.0, 50.0], [0.5, 0.6], label="InGap")
    hs_2d.format(xlabel="Time ($t$)", ylabel="Signal ($y$)", title="Broken Demo")
    svg = bax.fig.to_svg()
    assert "Broken Demo" in svg and "Sin" in svg and "#16a34a" in svg.lower()

    # Embedded ax.broken_axis() with both x and y breaks + formatting
    fig_e, ax_e = plt.subplots(refwidth=3.6)
    ebax = ax_e.broken_axis(
        xlims=[(0.0, 5.0), (20.0, 25.0)], ylims=[(0.0, 2.0), (8.0, 10.0)]
    )
    ebax.plot(
        [0.0, 5.0, 20.0, 25.0], [0.5, 1.5, 8.5, 9.5], color="#2563eb", label="Jump"
    )
    ebax.format(xlabel="X", ylabel="Y", title="Embedded", abc="a.")
    svg_e = fig_e.to_svg()
    assert "Embedded" in svg_e and "#2563eb" in svg_e.lower()


def test_smith_transforms_all_inputs_formats_and_errors() -> None:
    assert _normalize_linestyle(None) == "none"
    assert _normalize_linestyle("dashed") == "--"
    with pytest.raises(TypeError):
        _normalize_linestyle(123)  # type: ignore[arg-type]

    assert _normalize_marker(None) == "none"
    assert _normalize_marker("none") == "none"
    assert _normalize_marker(".") == "o"
    with pytest.raises(TypeError):
        _normalize_marker(123)  # type: ignore[arg-type]

    assert _coerce_optional_float_seq(None, name="r") is None
    assert _coerce_optional_float_seq(1.5, name="r") == pytest.approx([1.5])
    with pytest.raises(TypeError):
        _coerce_optional_float_seq("bad", name="r")
    with pytest.raises(ValueError):
        _coerce_real_1d([1.0 + 2.0j])

    # Complex / masked / object arrays & scalar missing
    zr_nan, zi_nan = _coerce_complex_or_real_1d(None)
    assert np.isnan(zr_nan[0]) and np.isnan(zi_nan[0])
    ma_c = np.ma.masked_array([50.0 + 10.0j, 25.0 - 5.0j], mask=[False, True])
    zr_m, zi_m = _coerce_complex_or_real_1d(ma_c)
    assert zr_m[0] == 50.0 and np.isnan(zr_m[1])
    obj_c = np.array([50.0 + 10.0j, None, 25.0], dtype=object)
    zr_o, zi_o = _coerce_complex_or_real_1d(obj_c)
    assert zr_o[0] == 50.0 and np.isnan(zr_o[1]) and zi_o[2] == 0.0

    # Dict/mapping, 2-tuple (seq+scalar, scalar+seq, scalar+scalar), 2D (N,2) & (N,1) complex
    zr1, zi1 = _extract_impedance_pair({"r": [25.0, 50.0], "x": [10.0, -10.0]})
    assert zr1.tolist() == [25.0, 50.0] and zi1.tolist() == [10.0, -10.0]
    zr2, zi2 = _extract_impedance_pair({"z": [50.0 + 0j, 75.0 + 25j]})
    assert zr2.tolist() == [50.0, 75.0]
    zr3, zi3 = _extract_impedance_pair(
        {"freq": [1e9, 2e9], "a": [10.0, 20.0], "b": [1.0, 2.0]}
    )
    assert zr3.tolist() == [10.0, 20.0] and zi3.tolist() == [1.0, 2.0]
    zr4, zi4 = _extract_impedance_pair({"freq": [1e9], "col": [50.0 + 5j]})
    assert zr4[0] == 50.0 and zi4[0] == 5.0
    with pytest.raises(ValueError, match="could not infer"):
        _extract_impedance_pair({"a": [1], "b": [2], "c": [3]})

    assert _extract_impedance_pair(([10.0, 20.0], 5.0))[1].tolist() == [5.0, 5.0]
    assert _extract_impedance_pair((10.0, [5.0, 6.0]))[0].tolist() == [10.0, 10.0]
    assert _extract_impedance_pair((50.0, 25.0))[0].tolist() == [50.0]
    assert _extract_impedance_pair(np.array([[50.0, 10.0], [75.0, -5.0]]))[
        1
    ].tolist() == [10.0, -5.0]
    assert _extract_impedance_pair(np.array([[50.0 + 5j], [75.0 - 5j]]))[
        0
    ].tolist() == [50.0, 75.0]
    with pytest.raises(ValueError, match="2D complex"):
        _extract_impedance_pair(np.zeros((2, 2), dtype=np.complex128))
    with pytest.raises(ValueError, match="2D real"):
        _extract_impedance_pair(np.zeros((2, 3), dtype=np.float64))

    # _format_freq across all unit scales
    assert _format_freq(None) == ""
    assert _format_freq(b"2.4 GHz") == "2.4 GHz"
    assert _format_freq(float("inf")) == ""
    assert _format_freq(2.4, unit="GHz") == "2.4 GHz"
    assert _format_freq(1.5e12) == "1.5 THz"
    assert _format_freq(2.4e9) == "2.4 GHz"
    assert _format_freq(100e6) == "100 MHz"
    assert _format_freq(50e3) == "50 kHz"
    assert _format_freq(500.0) == "500 Hz"

    # _resolve_frequency_annotations: mapping, tuple list, index list, auto-sampling, mismatch error
    zr_f = np.linspace(25.0, 75.0, 10)
    zi_f = np.linspace(-20.0, 20.0, 10)
    freqs = np.linspace(1e9, 10e9, 10)
    m_map, _, _ = _resolve_frequency_annotations(
        zr=zr_f,
        zi=zi_f,
        z0=50.0,
        z_source=None,
        freqs={0: "1G", 9: "10G"},
        freq_markers=None,
        freq_unit=None,
        max_freq_markers=3,
        show_start_marker=True,
        show_end_marker=True,
        start_label=None,
        end_label=None,
    )
    assert m_map == [(0, "1G"), (9, "10G")]
    m_idx, _, _ = _resolve_frequency_annotations(
        zr=zr_f,
        zi=zi_f,
        z0=50.0,
        z_source=None,
        freqs=freqs,
        freq_markers=[2, 5],
        freq_unit=None,
        max_freq_markers=3,
        show_start_marker=True,
        show_end_marker=True,
        start_label=None,
        end_label=None,
    )
    assert m_idx is not None and len(m_idx) == 2
    m_auto, sl, el = _resolve_frequency_annotations(
        zr=zr_f,
        zi=zi_f,
        z0=50.0,
        z_source=None,
        freqs=freqs,
        freq_markers=None,
        freq_unit=None,
        max_freq_markers=3,
        show_start_marker=True,
        show_end_marker=True,
        start_label=None,
        end_label=None,
    )
    assert m_auto is not None and len(m_auto) == 3 and sl == "1 GHz" and el == "10 GHz"
    with pytest.raises(ValueError, match="freqs length"):
        _resolve_frequency_annotations(
            zr=zr_f,
            zi=zi_f,
            z0=50.0,
            z_source=None,
            freqs=[1e9, 2e9],
            freq_markers=None,
            freq_unit=None,
            max_freq_markers=3,
            show_start_marker=True,
            show_end_marker=True,
            start_label=None,
            end_label=None,
        )

    # z_to_gamma, gamma_to_z, y_to_gamma, vswr_from_gamma edge cases (inf, huge impedance, pole)
    g = z_to_gamma([50.0, np.inf, 1e120 + 0j, np.nan], z0=50.0)
    assert g[0] == pytest.approx(0.0 + 0.0j)
    assert g[1] == pytest.approx(1.0 + 0.0j)
    assert g[2] == pytest.approx(1.0 + 0.0j)
    assert np.isnan(g[3].real)
    z_back = gamma_to_z([0.0 + 0.0j, 0.5 + 0.2j, 1.0 + 0.0j], z0=50.0)
    assert z_back[0] == pytest.approx(50.0 + 0.0j)
    assert np.isnan(z_back[2].real)
    gy = y_to_gamma([0.02 + 0.0j], y0=0.02)
    assert gy[0] == pytest.approx(0.0 + 0.0j)
    vswr = vswr_from_gamma([0.0, 0.5, 1.0, np.nan])
    assert vswr[0] == pytest.approx(1.0) and vswr[1] == pytest.approx(3.0)
    assert np.isinf(vswr[2]) and np.isnan(vswr[3])
    with pytest.raises(ValueError, match="z0"):
        z_to_gamma([50.0], z0=0.0)

    # Smoke render smith_grid with admittance & vswr
    fig, ax = plt.subplots(refwidth=3.2)
    smith_grid(ax, admittance=True, vswr=[1.5, 2.5])
    assert "<circle" in fig.to_svg() or "<path" in fig.to_svg()
