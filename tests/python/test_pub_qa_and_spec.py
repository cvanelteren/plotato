"""Tests for Automated Publication QA (`fig.check()`), `FigureSpec` 1.0 schema, and presets."""

from __future__ import annotations

import json

import plotato as plt
import pytest


def test_figure_spec_1_0_roundtrip_schema_and_validation() -> None:
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    ax.plot([0, 1, 2, 3], [0.5, 1.2, 0.9, 1.8], label="Signal")
    ax.format(xlabel="Time ($t$)", ylabel="Amplitude ($y$)", title="Round-Trip")
    ax.legend()

    assert fig.spec_version == "1.0"
    assert fig.schema_version == 1

    spec_json = fig.to_spec_json()
    doc = json.loads(spec_json)
    assert doc["spec_version"] == "1.0"
    assert doc["schema_version"] == 1

    restored = plt.Figure.from_spec_json(spec_json)
    assert restored.spec_version == "1.0"
    assert restored.schema_version == 1
    assert "<svg" in restored.to_svg()

    schema = plt.figure_spec_schema()
    assert schema == plt.Figure.spec_schema()
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["properties"]["spec_version"]["const"] == "1.0"
    assert schema["properties"]["schema_version"]["const"] == 1
    assert "AxesSpec" in schema["$defs"]

    val_fig = plt.validate_figure_spec(fig)
    assert val_fig["valid"] is True
    assert val_fig["spec_version"] == "1.0"
    assert val_fig["schema_version"] == 1
    assert val_fig["axes_count"] == 1
    assert val_fig["series_count"] == 1
    assert val_fig["errors"] == []

    val_dict = plt.validate_figure_spec(doc)
    assert val_dict["valid"] is True

    # Invalid spec_version fails cleanly
    bad_doc = dict(doc)
    bad_doc["spec_version"] = "2.0"
    val_bad = plt.validate_figure_spec(bad_doc)
    assert val_bad["valid"] is False
    assert any(err["path"] == "/spec_version" for err in val_bad["errors"])

    with pytest.raises(ValueError, match="spec_version"):
        plt.Figure.from_spec_json(json.dumps(bad_doc))

    # Malformed JSON returns structured invalid report
    val_syntax = plt.validate_figure_spec("{broken json")
    assert val_syntax["valid"] is False
    assert len(val_syntax["errors"]) >= 1


def test_qa_presets_catalog_and_single_double_a4_custom_specs() -> None:
    presets = plt.journal_qa_presets()
    by_name = {p["name"]: p for p in presets}
    for required in ("nature", "science", "pnas", "a4", "single_col", "double_col"):
        assert required in by_name
    assert by_name["a4"]["col2_mm"] == 210.0
    assert by_name["a4"]["max_height_mm"] == 297.0
    assert by_name["single_col"]["col1_mm"] == 89.0
    assert by_name["double_col"]["col1_mm"] == 180.0

    # Clean single_col figure passes in strict mode
    fig, ax = plt.subplots(figsize=(89.0 / 25.4, 65.0 / 25.4))
    ax.plot([0, 1, 2], [0.2, 0.9, 1.4], label="Series")
    ax.format(xlabel="Time ($t$)", ylabel="Signal ($y$)")

    rep = fig.check(journal="single_col", strict=True)
    assert isinstance(rep, plt.QaReport)
    assert isinstance(rep, plt.CheckReport)
    assert rep.ok is True
    assert rep.strict is True
    assert rep.issues == []
    assert rep.score == 100
    assert "PASS" in str(rep)

    # Tall figure exceeds A4 height: passes non-strict, fails strict
    tall_fig, tall_ax = plt.subplots(figsize=(170.0 / 25.4, 320.0 / 25.4))
    tall_ax.plot([0, 1], [0, 1])
    tall_ax.format(xlabel="Time ($t$)", ylabel="Signal ($y$)")

    rep_lenient = tall_fig.check(journal="a4", strict=False)
    assert rep_lenient.ok is True
    assert any(i.code == "journal_height_exceeded" for i in rep_lenient.issues)

    rep_strict = tall_fig.check(journal="a4", strict=True)
    assert rep_strict.ok is False
    assert rep_strict.strict is True

    # Custom journal specification dict
    custom_spec = {
        "name": "lab_report",
        "display_name": "Lab Report",
        "col1_mm": 89.0,
        "col2_mm": 175.0,
        "max_height_mm": 220.0,
        "min_font_pt": 6.0,
    }
    rep_custom_ok = fig.check(journal=custom_spec, strict=True)
    assert rep_custom_ok.ok is True
    assert rep_custom_ok.journal == "lab_report"

    rep_custom_fail = tall_fig.check(journal=custom_spec, strict=True)
    assert rep_custom_fail.ok is False


def test_qa_detects_overlaps_clipping_and_low_series_contrast() -> None:
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    # Near-white line on white background triggers low_series_contrast
    ax.plot([0, 1, 2], [0, 1, 2], color="#f5f5f5", label="Ghost Series")
    ax.format(xlabel="Time ($t$)", ylabel="Signal ($y$)")
    # Two overlapping annotations at nearly identical coordinates -> text_overlap
    ax.text(0.50, 0.50, "Label One", transform="axes", ha="center", va="center")
    ax.text(0.51, 0.50, "Label Two", transform="axes", ha="center", va="center")
    # Off-axes clipped annotation and off-canvas figure text -> canvas_clipping
    ax.text(
        1.15,
        0.50,
        "Clipped Outside Axes",
        transform="axes",
        ha="left",
        va="center",
        clip_on=True,
    )
    fig.text(1.05, 0.50, "Way Outside Canvas", ha="left", va="center")

    rep = fig.check(strict=True)
    assert rep.ok is False
    codes = {issue.code for issue in rep.issues}
    assert "text_overlap" in codes
    assert "canvas_clipping" in codes
    assert "low_series_contrast" in codes

    for issue in rep.issues:
        assert isinstance(issue, plt.QaIssue)
        assert issue.severity in {"error", "warning", "info"}
        assert issue.element is not None
        assert issue.metric is not None
        assert issue.fix_hint is not None

    as_dict = rep.to_dict()
    assert as_dict["ok"] is False
    assert as_dict["strict"] is True
    assert len(as_dict["findings"]) == len(rep.issues)
    assert len(rep["issues"]) == len(rep.issues)
