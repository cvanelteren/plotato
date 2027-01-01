"""Comprehensive tests for Plotato's bidirectional interactive figure editor."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

import plotato as plt
from plotato.editor import EditorSession, apply_tweaks, edit, edit_mode, plan_rewrites


def _exec_script(script_path: Path, *, with_edit_mode: bool = True) -> dict[str, Any]:
    """Execute a temporary Python script with real filename so callsite capture sees it."""
    source = script_path.read_text(encoding="utf-8")
    code = compile(source, str(script_path), "exec")
    ns: dict[str, Any] = {"__name__": "__main__", "__file__": str(script_path)}
    if with_edit_mode:
        with edit_mode(True):
            exec(code, ns, ns)
    else:
        exec(code, ns, ns)
    return ns


def _http_req(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any] | str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = dict(headers or {})
    if data is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            raw = resp.read().decode("utf-8")
            ctype = resp.headers.get("Content-Type", "")
            return (resp.status, json.loads(raw) if "application/json" in ctype else raw)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        try:
            return (exc.code, json.loads(raw))
        except json.JSONDecodeError:
            return (exc.code, raw)


# ---------------------------------------------------------------------------
# 1. Opt-In Callsite Capture & Stable Artist IDs
# ---------------------------------------------------------------------------


def test_capture_is_inactive_by_default_zero_overhead() -> None:
    fig, ax = plt.subplots()
    ax.plot([0.0, 1.0, 2.0], [0.0, 1.0, 4.0], label="Signal")
    ax.set_title("Static Title")
    ax.set_xlabel("Time ($t$)")
    ax.set_ylabel("Amplitude ($y$)")
    ax.set_xlim(0.0, 2.5)
    ax.set_ylim(-0.5, 4.5)
    ax.text(1.0, 2.0, "Label")
    ax.annotate("Note", xy=(1.0, 1.0), xytext=(1.5, 2.5), arrowprops={"color": "#111827"})
    ax.legend(loc="ul")
    fig.suptitle("Overview")
    assert fig._tracked_artists == {}


def test_capture_records_provenance_and_skips_internal_frames(tmp_path: Path) -> None:
    script = tmp_path / "demo_capture.py"
    script.write_text(
        "\n".join(
            [
                "import plotato as plt",
                "from plotato.patches import Rectangle",
                "fig, ax = plt.subplots()",
                "ax.plot([0.0, 1.0, 2.0], [0.0, 2.0, 1.0], label='Run A')",
                "ax.set_title('Spectrum')",
                "ax.set_xlabel('Frequency ($f$)')",
                "ax.set_ylabel('Power ($P$)')",
                "ax.set_xlim(-0.5, 2.5)",
                "ax.set_ylim(-0.2, 2.5)",
                "ax.text(1.0, 2.1, 'Peak', gid='peak_lbl', fontsize=10.0)",
                "ax.annotate('Max', xy=(1.0, 2.0), xytext=(1.4, 2.2), arrowprops={'color': '#111827'})",
                "ax.legend(loc='ur')",
                "ax.add_patch(Rectangle((0.2, 0.2), 0.4, 0.5))",
                "fig.suptitle('Main Figure')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    ns = _exec_script(script, with_edit_mode=True)
    fig = ns["fig"]
    tracked = fig._tracked_artists

    expected_ids = {
        "ax0_title": 5,
        "ax0_xlabel": 6,
        "ax0_ylabel": 7,
        "ax0_xlim": 8,
        "ax0_ylim": 9,
        "peak_lbl": 10,
        "ax0_annotate_0": 11,
        "ax0_legend_0": 12,
        "ax0_patch_0": 13,
        "fig_suptitle": 14,
    }
    resolved_script = str(script.resolve())
    for aid, expected_line in expected_ids.items():
        assert aid in tracked, f"missing tracked artist {aid}"
        prov = tracked[aid].provenance
        assert prov is not None
        assert prov.file_path == resolved_script
        assert prov.lineno == expected_line
        assert "python/plotato" not in prov.file_path.replace("\\", "/")


def test_capture_activates_via_env_var_and_suspends_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PLOTATO_EDIT", "1")
    script = tmp_path / "env_demo.py"
    script.write_text(
        "\n".join(
            [
                "import plotato as plt",
                "fig, ax = plt.subplots()",
                "ax.text(0.5, 0.5, 'Tracked')",
                "with plt.edit_mode(False):",
                "    ax.text(0.8, 0.8, 'Untracked')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    ns = _exec_script(script, with_edit_mode=False)
    tracked = ns["fig"]._tracked_artists
    assert list(tracked.keys()) == ["ax0_text_0"]
    assert tracked["ax0_text_0"].props["text"] == "Tracked"
    assert os.environ.get("PLOTATO_EDIT") == "1"


# ---------------------------------------------------------------------------
# 2. Mode A: Span-Preserving Python Source Rewrite (AST + tokenize)
# ---------------------------------------------------------------------------


def test_span_preserving_rewrite_literals_comments_and_new_kwargs(tmp_path: Path) -> None:
    script = tmp_path / "literal_plot.py"
    original = (
        "# Top-level header comment must survive verbatim\n"
        "import plotato as plt\n"
        "\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([-1.0, 0.0, 2.0], [-0.5, 1.5, 0.8], label='Series α')\n"
        "ax.text(-0.5, 1.25, 'Peak α')  # inline comment stays intact\n"
        "ax.set_xlim(-1.2, 2.4)\n"
        "ax.legend(\n"
        "    loc='ul',  # legend corner comment\n"
        ")\n"
        "ax.annotate(\n"
        "    'Callout',\n"
        "    xy=(0.0, 1.5),\n"
        "    xytext=(0.8, 1.9),  # keep this comment\n"
        "    arrowprops={'color': '#111827'},\n"
        ")\n"
        "fig.suptitle(\"Analysis Summary\")\n"
    )
    script.write_text(original, encoding="utf-8")
    ns = _exec_script(script, with_edit_mode=True)
    fig = ns["fig"]

    pending = {
        "ax0_text_0": {
            "x": -0.25,
            "y": 1.6,
            "text": "Updated Peak α",
            "fontsize": 11.5,
            "color": "#dc2626",
            "ha": "center",
        },
        "ax0_xlim": {"xlim": [-1.5, 3.0]},
        "ax0_legend_0": {"loc": "lr", "fontsize": 9.5},
        "ax0_annotate_0": {"xytext": [1.15, 2.1], "text": "Shifted Callout"},
        "fig_suptitle": {"text": "Revised Summary", "color": "#1d4ed8"},
    }
    plan = plan_rewrites(fig._tracked_artists, pending)

    assert plan.sidecar_tweaks == {}
    resolved = script.resolve()
    assert resolved in plan.source_rewrites
    rw = plan.source_rewrites[resolved]
    updated = rw.updated_text

    # Comments, blank lines, quote style, and UTF-8 characters preserved verbatim
    assert "# Top-level header comment must survive verbatim\n" in updated
    assert "  # inline comment stays intact\n" in updated
    assert "  # legend corner comment\n" in updated
    assert "  # keep this comment\n" in updated
    assert "ax.text(-0.25, 1.6, 'Updated Peak α', fontsize=11.5, color=\"#dc2626\", ha=\"center\")  # inline comment stays intact" in updated
    assert "ax.set_xlim(-1.5, 3.0)" in updated
    assert "loc='lr',  # legend corner comment" in updated
    assert "fontsize=9.5," in updated
    assert "xytext=(1.15, 2.1),  # keep this comment" in updated
    assert "'Shifted Callout'," in updated
    assert 'fig.suptitle("Revised Summary", color="#1d4ed8")' in updated
    assert "@@" in rw.unified_diff


def test_span_preserving_rewrite_empty_legend_and_format_call(tmp_path: Path) -> None:
    script = tmp_path / "format_demo.py"
    script.write_text(
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0], label='Line')\n"
        "ax.format(title='Old Title', xlabel='Time ($t$)', xlim=(0.0, 1.0))\n"
        "ax.legend()\n",
        encoding="utf-8",
    )
    ns = _exec_script(script, with_edit_mode=True)
    fig = ns["fig"]

    plan = plan_rewrites(
        fig._tracked_artists,
        {
            "ax0_title": {"text": "New Title"},
            "ax0_xlim": {"xlim": [-0.2, 1.4]},
            "ax0_legend_0": {"loc": "ll"},
        },
    )
    updated = plan.source_rewrites[script.resolve()].updated_text
    assert "ax.format(title='New Title', xlabel='Time ($t$)', xlim=(-0.2, 1.4))" in updated
    assert 'ax.legend(loc="ll")' in updated


# ---------------------------------------------------------------------------
# 3. Mode B: Dynamic / Loop Fallback -> Tweaks Sidecar + apply_tweaks()
# ---------------------------------------------------------------------------


def test_dynamic_and_loop_expressions_route_to_sidecar_and_roundtrip(tmp_path: Path) -> None:
    script = tmp_path / "dynamic_plot.py"
    original = (
        "import numpy as np\n"
        "import plotato as plt\n"
        "\n"
        "xs = np.linspace(0.0, 4.0, 50)\n"
        "ys = np.sin(xs)\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot(xs, ys, label='Wave')\n"
        "peak_x = float(xs[10])\n"
        "peak_y = float(ys[10])\n"
        "ax.text(peak_x, peak_y, f'val={peak_y:.2f}', gid='dyn_lbl')\n"
        "for i, label in enumerate(['A', 'B']):\n"
        "    ax.text(0.5 + i, 0.2, label, gid=f'loop_{i}')\n"
        "ax.legend(loc='ur')\n"
    )
    script.write_text(original, encoding="utf-8")
    ns = _exec_script(script, with_edit_mode=True)
    fig = ns["fig"]

    pending = {
        "dyn_lbl": {"x": 1.75, "y": 0.9, "text": "Pinned Peak", "fontsize": 11.0},
        "loop_1": {"x": 2.2, "y": 0.4, "color": "#059669"},
    }
    plan = plan_rewrites(fig._tracked_artists, pending)

    # Dynamic expression fields and loop call must NOT mangle source code
    assert "dyn_lbl" in plan.sidecar_tweaks
    assert "loop_1" in plan.sidecar_tweaks
    assert "x" in plan.sidecar_tweaks["dyn_lbl"]["changes"]
    assert "text" in plan.sidecar_tweaks["dyn_lbl"]["changes"]
    # Literal kwarg insertion on non-loop dynamic call works cleanly while dynamic args go to sidecar
    assert any(d.artist_id == "loop_1" and "loop" in d.reason.lower() for d in plan.diagnostics)
    assert any(d.artist_id == "dyn_lbl" and "dynamic" in d.reason.lower() for d in plan.diagnostics)
    # Loop line itself is untouched if source rewrite occurred for dyn_lbl.fontsize
    if script.resolve() in plan.source_rewrites:
        assert "for i, label in enumerate(['A', 'B']):" in plan.source_rewrites[script.resolve()].updated_text

    # Force-save full sidecar and verify apply_tweaks() round-trip on fresh figure with edit mode OFF
    full_plan = plan_rewrites(
        fig._tracked_artists,
        {
            "ax0_text_0": {"x": 2.5, "y": 0.75, "text": "Restored Text", "fontsize": 12.0, "color": "#dc2626"},
            "ax0_legend_0": {"loc": "ll"},
        },
        default_sidecar_path=script.with_suffix(".tweaks.json"),
        force_sidecar=True,
    )
    assert full_plan.sidecar_path is not None
    full_plan.sidecar_path.write_text(full_plan.sidecar_updated, encoding="utf-8")

    # Fresh figure with updated data and NO edit_mode active
    fig2, ax2 = plt.subplots()
    ax2.plot([0.0, 2.0, 4.0], [0.0, 1.0, 0.2], label="Updated Data")
    ax2.text(0.1, 0.1, "Initial")
    ax2.legend(loc="ur")

    applied = apply_tweaks(fig2, full_plan.sidecar_path)
    assert applied == 2
    spec2 = json.loads(fig2.to_json())
    ann0 = spec2["axes"][0]["annotations"][0]
    assert ann0["text"] == "Restored Text"
    assert ann0["x"] == pytest.approx(2.5)
    assert ann0["y"] == pytest.approx(0.75)
    assert ann0["font_size"] == pytest.approx(12.0)
    assert spec2["guides"][0]["Legend"]["loc"] == "LowerLeft"

    # Also verify Figure.apply_tweaks chaining method
    fig3, ax3 = plt.subplots()
    ax3.plot([0.0, 1.0], [0.0, 1.0], label="New")
    ax3.text(0.0, 0.0, "Orig")
    ax3.legend(loc="ur")
    assert fig3.apply_tweaks(full_plan.sidecar_path) is fig3
    assert json.loads(fig3.to_json())["axes"][0]["annotations"][0]["text"] == "Restored Text"


# ---------------------------------------------------------------------------
# 4. Loopback Server Security, Diff Preview, Save, Undo, Reload & Shutdown
# ---------------------------------------------------------------------------


def test_editor_server_rejects_non_loopback_bind() -> None:
    fig, ax = plt.subplots()
    ax.plot([0.0, 1.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="127.0.0.1"):
        EditorSession(fig, host="0.0.0.0")


def test_editor_server_security_and_full_save_undo_roundtrip(tmp_path: Path) -> None:
    script = tmp_path / "studio_demo.py"
    unrelated = tmp_path / "unrelated.py"
    unrelated.write_text("# Do not touch\nx = 1\n", encoding="utf-8")
    initial_src = (
        "# User analysis plot\n"
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0, 2.0, 3.0], [0.0, 1.4, 0.9, 2.1], label='Measured')\n"
        "ax.set_title('Initial Title')\n"
        "ax.set_xlabel('Time ($t$)')\n"
        "ax.set_ylabel('Response ($y$)')\n"
        "ax.text(1.0, 1.5, 'Peak', color='#2563eb')\n"
        "ax.legend(loc='ul')\n"
    )
    script.write_text(initial_src, encoding="utf-8")
    ns = _exec_script(script, with_edit_mode=True)
    fig = ns["fig"]

    session = edit(fig, block=False, open_browser=False)
    try:
        assert session.is_running
        assert session.port > 0
        assert session.base_url.startswith("http://127.0.0.1:")

        # 1. Security: missing / wrong token -> 403
        st, _ = _http_req(f"{session.base_url}/")
        assert st == 403
        st, _ = _http_req(f"{session.base_url}/api/state")
        assert st == 403
        st, _ = _http_req(
            f"{session.base_url}/api/state",
            headers={"X-Plotato-Token": "wrong-token"},
        )
        assert st == 403

        # 2. Security: forged Origin / Referer -> 403
        auth_headers = {"X-Plotato-Token": session.token}
        st, _ = _http_req(
            f"{session.base_url}/api/state",
            headers={**auth_headers, "Origin": "https://evil.example"},
        )
        assert st == 403
        st, _ = _http_req(
            f"{session.base_url}/api/state",
            headers={**auth_headers, "Referer": "https://evil.example/page"},
        )
        assert st == 403

        # 3. Valid HTML shell: zero CDN links, zero banned Unicode dot characters
        st, html = _http_req(session.url)
        assert st == 200
        assert isinstance(html, str)
        assert "<title>Plotato Studio Editor</title>" in html
        assert "https://" not in html
        assert 'src="http' not in html
        assert 'href="http' not in html
        for forbidden_dot in ("\u00b7", "\u2022", "\u25cf", "\u2219"):
            assert forbidden_dot not in html

        # 4. Initial state inspection
        st, state = _http_req(f"{session.base_url}/api/state", headers=auth_headers)
        assert st == 200
        assert isinstance(state, dict)
        assert "<svg" in state["svg"]
        assert state["script_name"] == "studio_demo.py"
        assert state["can_undo"] is False

        # 5. Live update -> re-renders SVG and returns unified diff preview
        st, updated = _http_req(
            f"{session.base_url}/api/update",
            method="POST",
            headers=auth_headers,
            payload={
                "artist_id": "ax0_text_0",
                "changes": {"x": 1.35, "y": 1.85, "text": "Peak Signal", "fontsize": 11.0},
            },
        )
        assert st == 200
        assert isinstance(updated, dict)
        assert "Peak Signal" in updated["svg"]
        assert updated["preview"]["has_source_changes"] is True
        diff_str = updated["preview"]["source_diffs"][0]["diff"]
        assert "-ax.text(1.0, 1.5, 'Peak', color='#2563eb')" in diff_str
        assert "+ax.text(1.35, 1.85, 'Peak Signal', color='#2563eb', fontsize=11.0)" in diff_str

        # 6. Security: path traversal & unrelated file -> 403
        for bad_target in (
            str(unrelated),
            str(tmp_path / ".." / "etc" / "passwd"),
            "/etc/passwd",
        ):
            st, err = _http_req(
                f"{session.base_url}/api/save",
                method="POST",
                headers=auth_headers,
                payload={"mode": "code", "target_path": bad_target},
            )
            assert st == 403
            assert isinstance(err, dict)
            assert "error" in err
        assert unrelated.read_text(encoding="utf-8") == "# Do not touch\nx = 1\n"

        # 7. Valid save to code -> atomically rewrites script, enables undo
        st, saved = _http_req(
            f"{session.base_url}/api/save",
            method="POST",
            headers=auth_headers,
            payload={"mode": "code"},
        )
        assert st == 200
        assert isinstance(saved, dict)
        assert saved["saved_files"] == ["studio_demo.py"]
        assert saved["can_undo"] is True
        on_disk = script.read_text(encoding="utf-8")
        assert "ax.text(1.35, 1.85, 'Peak Signal', color='#2563eb', fontsize=11.0)" in on_disk
        assert "# User analysis plot\n" in on_disk

        # 8. Undo last save -> restores original file verbatim
        st, undone = _http_req(
            f"{session.base_url}/api/undo",
            method="POST",
            headers=auth_headers,
            payload={},
        )
        assert st == 200
        assert isinstance(undone, dict)
        assert undone["restored_files"] == ["studio_demo.py"]
        assert undone["can_undo"] is False
        assert script.read_text(encoding="utf-8") == initial_src

        # 9. External file modification detection via /api/status + /api/reload
        time.sleep(0.02)
        script.write_text(
            initial_src.replace("'Initial Title'", "'External IDE Title'"),
            encoding="utf-8",
        )
        st, status_doc = _http_req(f"{session.base_url}/api/status", headers=auth_headers)
        assert st == 200
        assert isinstance(status_doc, dict)
        assert status_doc["external_change"] is True

        st, reloaded = _http_req(
            f"{session.base_url}/api/reload",
            method="POST",
            headers=auth_headers,
            payload={},
        )
        assert st == 200
        assert isinstance(reloaded, dict)
        assert "External IDE Title" in reloaded["svg"]
        assert reloaded["external_change"] is False

        # 10. Clean shutdown via /api/shutdown
        st, shut = _http_req(
            f"{session.base_url}/api/shutdown",
            method="POST",
            headers=auth_headers,
            payload={},
        )
        assert st == 200
        assert isinstance(shut, dict)
        assert shut["shutdown"] is True
    finally:
        session.stop()


def test_fig_show_edit_true_starts_and_close_stops_session() -> None:
    with edit_mode(True):
        fig, ax = plt.subplots()
        ax.plot([0.0, 1.0, 2.0], [0.0, 2.0, 1.0])
        ax.set_title("Show Edit Entry")
    session = fig.show(edit=True, block=False, open_browser=False)
    try:
        assert isinstance(session, EditorSession)
        assert session.is_running
        st, state = _http_req(
            f"{session.base_url}/api/state",
            headers={"X-Plotato-Token": session.token},
        )
        assert st == 200
        assert isinstance(state, dict)
        assert "Show Edit Entry" in state["svg"]
    finally:
        fig.close()
    assert not session.is_running


def test_same_line_multiple_calls_rewrites_exact_column_span(tmp_path: Path) -> None:
    script = tmp_path / "same_line.py"
    script.write_text(
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "ax.text(0.1, 0.2, 'Left', gid='left_t'); ax.text(0.8, 0.9, 'Right', gid='right_t')\n",
        encoding="utf-8",
    )
    ns = _exec_script(script, with_edit_mode=True)
    fig = ns["fig"]
    plan = plan_rewrites(
        fig._tracked_artists,
        {"right_t": {"x": 0.75, "text": "Moved Right"}},
    )
    updated = plan.source_rewrites[script.resolve()].updated_text
    assert "ax.text(0.1, 0.2, 'Left', gid='left_t'); ax.text(0.75, 0.9, 'Moved Right', gid='right_t')" in updated


def test_sidecar_save_undo_removes_new_sidecar_and_reset_reverts(tmp_path: Path) -> None:
    script = tmp_path / "untracked_demo.py"
    script.write_text(
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0, 2.0], [0.0, 1.0, 0.5], label='Series')\n"
        "ax.set_title('Untracked Title')\n"
        "ax.set_xlabel('Time ($t$)')\n"
        "ax.set_ylabel('Value ($y$)')\n"
        "ax.text(1.0, 0.8, 'Note')\n"
        "ax.legend(loc='ur')\n"
        "fig.suptitle('Top Banner')\n",
        encoding="utf-8",
    )
    # Run WITHOUT edit_mode -> artists are synthesized for UI and routed safely to sidecar
    ns = _exec_script(script, with_edit_mode=False)
    fig = ns["fig"]
    assert fig._tracked_artists == {}

    session = edit(fig, block=False, open_browser=False, script_path=script)
    auth_headers = {"X-Plotato-Token": session.token}
    try:
        st, state = _http_req(f"{session.base_url}/api/state", headers=auth_headers)
        assert st == 200
        assert isinstance(state, dict)
        ids = {a["artist_id"] for a in state["artists"]}
        assert {"fig_suptitle", "ax0_title", "ax0_xlabel", "ax0_ylabel", "ax0_xlim", "ax0_ylim", "ax0_text_0"} <= ids

        # Update multiple artists then test /api/reset
        st, upd = _http_req(
            f"{session.base_url}/api/update",
            method="POST",
            headers=auth_headers,
            payload={
                "updates": [
                    {"artist_id": "ax0_title", "changes": {"text": "Edited Title"}},
                    {"artist_id": "ax0_xlim", "changes": {"xlim": [-0.5, 2.5]}},
                    {"artist_id": "fig_suptitle", "changes": {"text": "Edited Banner"}},
                ]
            },
        )
        assert st == 200
        assert isinstance(upd, dict)
        assert "Edited Title" in upd["svg"]
        assert "Edited Banner" in upd["svg"]

        st, rst = _http_req(
            f"{session.base_url}/api/reset",
            method="POST",
            headers=auth_headers,
            payload={},
        )
        assert st == 200
        assert isinstance(rst, dict)
        assert "Untracked Title" in rst["svg"]
        assert rst["dirty_changes"] == {}

        # Make a tweak, save sidecar, verify file created, then undo -> sidecar deleted
        st, _ = _http_req(
            f"{session.base_url}/api/update",
            method="POST",
            headers=auth_headers,
            payload={"artist_id": "ax0_text_0", "changes": {"text": "Sidecar Note", "x": 1.4}},
        )
        assert st == 200
        st, saved = _http_req(
            f"{session.base_url}/api/save",
            method="POST",
            headers=auth_headers,
            payload={"mode": "sidecar"},
        )
        assert st == 200
        assert isinstance(saved, dict)
        sidecar = script.with_suffix(".tweaks.json")
        assert sidecar.is_file()
        assert saved["sidecar_files"] == [sidecar.name]

        st, undone = _http_req(
            f"{session.base_url}/api/undo",
            method="POST",
            headers=auth_headers,
            payload={},
        )
        assert st == 200
        assert isinstance(undone, dict)
        assert not sidecar.exists()
    finally:
        session.stop()


def test_gpui_editor_handoff_include_spec_and_web_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import plotato.viewer as viewer_mod

    script = tmp_path / "gpui_handoff.py"
    script.write_text(
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0, 2.0], [0.0, 1.5, 0.8], label='Curve')\n"
        "ax.text(1.0, 1.2, 'Original')\n"
        "ax.legend(loc='ur')\n",
        encoding="utf-8",
    )
    ns = _exec_script(script, with_edit_mode=True)
    fig = ns["fig"]

    captured_launch: dict[str, Any] = {}

    class _FakeProc:
        def __init__(self) -> None:
            self.terminated = False

        def poll(self) -> int | None:
            return 0 if self.terminated else None

        def terminate(self) -> None:
            self.terminated = True

        def wait(self, timeout: float | None = None) -> int:
            self.terminated = True
            return 0

        def kill(self) -> None:
            self.terminated = True

    fake_proc = _FakeProc()

    def _fake_launch_editor_window(
        spec_json: str,
        *,
        edit_port: int,
        edit_token: str,
        title: str | None = None,
        detached: bool = True,
    ) -> Any:
        captured_launch.update(
            {
                "spec_json": spec_json,
                "edit_port": edit_port,
                "edit_token": edit_token,
                "title": title,
                "detached": detached,
            }
        )
        return fake_proc

    monkeypatch.setattr(viewer_mod, "launch_editor_window", _fake_launch_editor_window)

    session = fig.show(edit=True, block=False, open_browser=True, backend="auto", title="GPUI Test")
    try:
        assert session.backend == "gpui"
        assert captured_launch["edit_port"] == session.port
        assert captured_launch["edit_token"] == session.token
        assert captured_launch["title"] == "GPUI Test"

        auth_headers = {"X-Plotato-Token": session.token}
        st, state = _http_req(
            f"{session.base_url}/api/state?include_spec=1",
            headers=auth_headers,
        )
        assert st == 200
        assert isinstance(state, dict)
        assert isinstance(state.get("spec_json"), str)
        assert json.loads(state["spec_json"])["axes"][0]["annotations"][0]["text"] == "Original"

        # Simulated GPUI loopback update returns fresh FigureSpec JSON for immediate wgpu re-render
        st, upd = _http_req(
            f"{session.base_url}/api/update",
            method="POST",
            headers=auth_headers,
            payload={
                "artist_id": "ax0_text_0",
                "changes": {"text": "Edited in GPUI", "fontsize": 12.0},
                "include_spec": True,
            },
        )
        assert st == 200
        assert isinstance(upd, dict)
        updated_spec = json.loads(upd["spec_json"])
        assert updated_spec["axes"][0]["annotations"][0]["text"] == "Edited in GPUI"
        assert updated_spec["axes"][0]["annotations"][0]["font_size"] == pytest.approx(12.0)
    finally:
        session.stop()
    assert fake_proc.terminated is True

    # Automatic web fallback when GPUI binary/display is unavailable
    opened_urls: list[str] = []
    monkeypatch.setattr(viewer_mod, "launch_editor_window", lambda *a, **kw: None)
    monkeypatch.setattr("webbrowser.open", lambda url: opened_urls.append(url) or True)
    web_sess = edit(fig, block=False, open_browser=True, backend="auto")
    try:
        assert web_sess.backend == "web"
        assert opened_urls == [web_sess.url]
    finally:
        web_sess.stop()


