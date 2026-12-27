"""Tests for explicit ``schema_version`` on serialized ``FigureSpec`` JSON."""

from __future__ import annotations

import json
from typing import Any

import plotato as plt
import pytest
from plotato._plotato import figure_spec_schema_version
from plotato.codemode import plotato_exec, plotato_inspect, plotato_schema


def test_figure_spec_emits_schema_version_and_exposes_property() -> None:
    expected = figure_spec_schema_version()
    assert expected == 1

    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    ax.plot([0, 1, 2], [0, 1, 4], label="quad")
    assert fig.schema_version == expected

    doc = json.loads(fig.to_json())
    assert doc["schema_version"] == expected

    restored = plt.Figure.from_json(json.dumps(doc))
    assert restored.schema_version == expected
    assert json.loads(restored.to_json())["schema_version"] == expected


def test_legacy_json_without_schema_version_loads_cleanly() -> None:
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    ax.plot([0, 1, 2], [1, 2, 3])
    doc = json.loads(fig.to_json())
    doc.pop("schema_version")
    assert "schema_version" not in doc

    legacy_json = json.dumps(doc)
    restored = plt.Figure.from_json(legacy_json)
    assert restored.schema_version == 1
    assert json.loads(restored.to_json())["schema_version"] == 1

    # Also works cleanly through plotato.codemode declarative spec path and inspect
    exec_res = plotato_exec(spec=legacy_json, output_format="svg")
    assert exec_res["ok"] is True
    assert "<svg" in exec_res["text"]
    assert exec_res["inspect"]["figure"]["schema_version"] == 1

    insp = plotato_inspect(legacy_json)
    assert insp["status"] == "ok"
    assert insp["figure"]["schema_version"] == 1


@pytest.mark.parametrize("bad_version", [0, 2, 999, -1, 1.5, "1", None, True])
def test_unsupported_or_malformed_schema_version_is_rejected(bad_version: Any) -> None:
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    ax.plot([0, 1], [0, 1])
    original_json = fig.to_json()
    doc = json.loads(original_json)
    doc["schema_version"] = bad_version
    bad_json = json.dumps(doc)

    with pytest.raises(ValueError, match="schema_version|invalid type|invalid value"):
        plt.Figure.from_json(bad_json)

    # In-place restore_from_json must also reject without mutating the existing figure
    with pytest.raises(ValueError, match="schema_version|invalid type|invalid value"):
        fig._handle.restore_from_json(bad_json)
    assert fig.to_json() == original_json

    with pytest.raises(ValueError, match="schema_version|invalid type|invalid value"):
        plotato_exec(spec=bad_json, output_format="svg")
    with pytest.raises(ValueError, match="schema_version|invalid type|invalid value"):
        plotato_inspect(bad_json)


def test_codemode_schema_and_inspect_report_schema_version() -> None:
    spec_doc = plotato_schema(topic="spec")
    assert spec_doc["schema_version"] == 1
    assert spec_doc["minimal_example"]["schema_version"] == 1

    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    ax.plot([0, 1, 2], [0, 2, 1])
    report = plotato_inspect(fig)
    assert report["figure"]["schema_version"] == 1
