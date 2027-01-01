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
            return (
                resp.status,
                json.loads(raw) if "application/json" in ctype else raw,
            )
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
    ax.annotate(
        "Note", xy=(1.0, 1.0), xytext=(1.5, 2.5), arrowprops={"color": "#111827"}
    )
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


def test_span_preserving_rewrite_literals_comments_and_new_kwargs(
    tmp_path: Path,
) -> None:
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
        'fig.suptitle("Analysis Summary")\n'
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
    assert (
        'ax.text(-0.25, 1.6, \'Updated Peak α\', fontsize=11.5, color="#dc2626", ha="center")  # inline comment stays intact'
        in updated
    )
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
    assert (
        "ax.format(title='New Title', xlabel='Time ($t$)', xlim=(-0.2, 1.4))" in updated
    )
    assert 'ax.legend(loc="ll")' in updated


# ---------------------------------------------------------------------------
# 3. Mode B: Dynamic / Loop Fallback -> Tweaks Sidecar + apply_tweaks()
# ---------------------------------------------------------------------------


def test_dynamic_and_loop_expressions_route_to_sidecar_and_roundtrip(
    tmp_path: Path,
) -> None:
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
    assert any(
        d.artist_id == "loop_1" and "loop" in d.reason.lower() for d in plan.diagnostics
    )
    assert any(
        d.artist_id == "dyn_lbl" and "dynamic" in d.reason.lower()
        for d in plan.diagnostics
    )
    # Loop line itself is untouched if source rewrite occurred for dyn_lbl.fontsize
    if script.resolve() in plan.source_rewrites:
        assert (
            "for i, label in enumerate(['A', 'B']):"
            in plan.source_rewrites[script.resolve()].updated_text
        )

    # Force-save full sidecar and verify apply_tweaks() round-trip on fresh figure with edit mode OFF
    full_plan = plan_rewrites(
        fig._tracked_artists,
        {
            "ax0_text_0": {
                "x": 2.5,
                "y": 0.75,
                "text": "Restored Text",
                "fontsize": 12.0,
                "color": "#dc2626",
            },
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
    assert (
        json.loads(fig3.to_json())["axes"][0]["annotations"][0]["text"]
        == "Restored Text"
    )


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

        # 1. Security: API requires token; root HTML is token-free & uses single-use /api/pair
        st, html_root = _http_req(f"{session.base_url}/")
        assert st == 200
        assert isinstance(html_root, str)
        assert session.token not in html_root
        assert session.token not in session.url

        st, _ = _http_req(f"{session.base_url}/api/state")
        assert st == 403
        st, _ = _http_req(
            f"{session.base_url}/api/state",
            headers={"X-Plotato-Token": "wrong-token"},
        )
        assert st == 403

        # 1b. Security: invalid Host header rejected on all routes (DNS rebinding guard)
        st, _ = _http_req(
            f"{session.base_url}/",
            headers={"Host": "evil.example"},
        )
        assert st == 403
        st, _ = _http_req(
            f"{session.base_url}/api/state",
            headers={"X-Plotato-Token": session.token, "Host": "evil.example"},
        )
        assert st == 403

        # 1c. Single-use pairing exchange issues token once, then rejects replay
        st, paired = _http_req(
            f"{session.base_url}/api/pair",
            method="POST",
            payload={"code": session.pair_code},
        )
        assert st == 200
        assert isinstance(paired, dict)
        assert paired["token"] == session.token
        st, _ = _http_req(
            f"{session.base_url}/api/pair",
            method="POST",
            payload={"code": session.pair_code},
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
        assert session.token not in html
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
                "changes": {
                    "x": 1.35,
                    "y": 1.85,
                    "text": "Peak Signal",
                    "fontsize": 11.0,
                },
            },
        )
        assert st == 200
        assert isinstance(updated, dict)
        assert "Peak Signal" in updated["svg"]
        assert updated["preview"]["has_source_changes"] is True
        diff_str = updated["preview"]["source_diffs"][0]["diff"]
        assert "-ax.text(1.0, 1.5, 'Peak', color='#2563eb')" in diff_str
        assert (
            "+ax.text(1.35, 1.85, 'Peak Signal', color='#2563eb', fontsize=11.0)"
            in diff_str
        )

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
        assert (
            "ax.text(1.35, 1.85, 'Peak Signal', color='#2563eb', fontsize=11.0)"
            in on_disk
        )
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
        st, status_doc = _http_req(
            f"{session.base_url}/api/status", headers=auth_headers
        )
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
    assert (
        "ax.text(0.1, 0.2, 'Left', gid='left_t'); ax.text(0.75, 0.9, 'Moved Right', gid='right_t')"
        in updated
    )


def test_sidecar_save_undo_removes_new_sidecar_and_reset_reverts(
    tmp_path: Path,
) -> None:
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
        assert {
            "fig_suptitle",
            "ax0_title",
            "ax0_xlabel",
            "ax0_ylabel",
            "ax0_xlim",
            "ax0_ylim",
            "ax0_text_0",
        } <= ids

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
            payload={
                "artist_id": "ax0_text_0",
                "changes": {"text": "Sidecar Note", "x": 1.4},
            },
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

    session = fig.show(
        edit=True, block=False, open_browser=True, backend="auto", title="GPUI Test"
    )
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
        assert (
            json.loads(state["spec_json"])["axes"][0]["annotations"][0]["text"]
            == "Original"
        )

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
        assert updated_spec["axes"][0]["annotations"][0]["font_size"] == pytest.approx(
            12.0
        )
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
        assert web_sess.token not in web_sess.url
    finally:
        web_sess.stop()


# ---------------------------------------------------------------------------
# 5. Blocker, Reliability & Defensive Control Regression Suite
# ---------------------------------------------------------------------------


def test_missing_col_offset_python310_disambiguation_and_sequential_saves(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    # Case A: missing col_offset on shared line with distinct literals -> matches exact call
    script = tmp_path / "py310_shared.py"
    script.write_text(
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "ax.text(0.1, 0.2, 'Left', gid='left_t'); ax.text(0.8, 0.9, 'Right', gid='right_t')\n",
        encoding="utf-8",
    )
    ns = _exec_script(script, with_edit_mode=True)
    fig = ns["fig"]
    for art in fig._tracked_artists.values():
        if art.provenance is not None:
            art.provenance = replace(
                art.provenance, col_offset=None, end_col_offset=None
            )

    plan = plan_rewrites(
        fig._tracked_artists, {"right_t": {"x": 0.72, "text": "Shifted Right"}}
    )
    assert plan.sidecar_tweaks == {}
    updated = plan.source_rewrites[script.resolve()].updated_text
    assert (
        "ax.text(0.1, 0.2, 'Left', gid='left_t'); ax.text(0.72, 0.9, 'Shifted Right', gid='right_t')"
        in updated
    )

    # Case B: missing col_offset on shared line with ambiguous identical calls -> routes to sidecar
    amb_script = tmp_path / "py310_ambiguous.py"
    amb_script.write_text(
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "ax.text(0.2, 0.3, 'Same'); ax.text(0.2, 0.3, 'Same')\n",
        encoding="utf-8",
    )
    ns_amb = _exec_script(amb_script, with_edit_mode=True)
    fig_amb = ns_amb["fig"]
    for art in fig_amb._tracked_artists.values():
        if art.provenance is not None:
            art.provenance = replace(
                art.provenance, col_offset=None, end_col_offset=None
            )
    plan_amb = plan_rewrites(
        fig_amb._tracked_artists, {"ax0_text_1": {"text": "Second"}}
    )
    assert "ax0_text_1" in plan_amb.sidecar_tweaks
    assert amb_script.resolve() not in plan_amb.source_rewrites

    # Case C: sequential two saves on a shared line where save #1 shifts columns of call #2
    seq_script = tmp_path / "seq_shared.py"
    seq_script.write_text(
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "ax.text(0.1, 0.2, 'A', gid='first_t'); ax.text(0.8, 0.9, 'B', gid='second_t')\n",
        encoding="utf-8",
    )
    ns_seq = _exec_script(seq_script, with_edit_mode=True)
    session = edit(ns_seq["fig"], block=False, open_browser=False)
    auth = {"X-Plotato-Token": session.token}
    try:
        st, _ = _http_req(
            f"{session.base_url}/api/update",
            method="POST",
            headers=auth,
            payload={
                "artist_id": "first_t",
                "changes": {"text": "Much Longer First Label"},
            },
        )
        assert st == 200
        st, _ = _http_req(
            f"{session.base_url}/api/save",
            method="POST",
            headers=auth,
            payload={"mode": "code"},
        )
        assert st == 200

        st, _ = _http_req(
            f"{session.base_url}/api/update",
            method="POST",
            headers=auth,
            payload={"artist_id": "second_t", "changes": {"text": "Updated Second"}},
        )
        assert st == 200
        st, _ = _http_req(
            f"{session.base_url}/api/save",
            method="POST",
            headers=auth,
            payload={"mode": "code"},
        )
        assert st == 200
        disk = seq_script.read_text(encoding="utf-8")
        assert "'Much Longer First Label'" in disk
        assert "'Updated Second'" in disk
    finally:
        session.stop()


def test_external_edit_conflict_on_save_and_undo(tmp_path: Path) -> None:
    script = tmp_path / "conflict_demo.py"
    orig = (
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "ax.text(0.5, 0.5, 'Original')\n"
    )
    script.write_text(orig, encoding="utf-8")
    ns = _exec_script(script, with_edit_mode=True)
    fig = ns["fig"]

    # External edit made BEFORE editor server even starts (between capture and Save)
    external_v1 = orig + "# manual IDE edit before save\n"
    script.write_text(external_v1, encoding="utf-8")

    session = edit(fig, block=False, open_browser=False)
    auth = {"X-Plotato-Token": session.token}
    try:
        st, _ = _http_req(
            f"{session.base_url}/api/update",
            method="POST",
            headers=auth,
            payload={"artist_id": "ax0_text_0", "changes": {"text": "Edited"}},
        )
        assert st == 200
        st, err = _http_req(
            f"{session.base_url}/api/save",
            method="POST",
            headers=auth,
            payload={"mode": "code"},
        )
        assert st == 409
        assert isinstance(err, dict)
        assert err.get("conflict") is True
        # File untouched and pending edits preserved
        assert script.read_text(encoding="utf-8") == external_v1
        st, cur = _http_req(f"{session.base_url}/api/state", headers=auth)
        assert st == 200 and isinstance(cur, dict)
        assert "ax0_text_0" in cur["dirty_changes"]
    finally:
        session.stop()

    # Fresh session: Save succeeds, then manual IDE edit occurs before Undo -> 409 & undo frame intact
    script.write_text(orig, encoding="utf-8")
    ns2 = _exec_script(script, with_edit_mode=True)
    session2 = edit(ns2["fig"], block=False, open_browser=False)
    auth2 = {"X-Plotato-Token": session2.token}
    try:
        st, _ = _http_req(
            f"{session2.base_url}/api/update",
            method="POST",
            headers=auth2,
            payload={"artist_id": "ax0_text_0", "changes": {"text": "Saved Text"}},
        )
        assert st == 200
        st, _ = _http_req(
            f"{session2.base_url}/api/save",
            method="POST",
            headers=auth2,
            payload={"mode": "code"},
        )
        assert st == 200

        manual_after_save = (
            script.read_text(encoding="utf-8") + "# manual edit after save\n"
        )
        script.write_text(manual_after_save, encoding="utf-8")

        st, err2 = _http_req(
            f"{session2.base_url}/api/undo", method="POST", headers=auth2, payload={}
        )
        assert st == 409
        assert isinstance(err2, dict) and err2.get("conflict") is True
        assert script.read_text(encoding="utf-8") == manual_after_save
        st, cur2 = _http_req(f"{session2.base_url}/api/state", headers=auth2)
        assert st == 200 and isinstance(cur2, dict) and cur2["can_undo"] is True
    finally:
        session2.stop()


def test_partial_save_rollback_and_full_undo_restores_proxies_and_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import plotato._editor_storage as storage_mod

    script = tmp_path / "atomic_demo.py"
    orig = (
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "val = 0.5\n"
        "ax.text(0.2, 0.3, 'Literal')\n"
        "ax.text(val, 0.8, f'dyn={val}')\n"
    )
    script.write_text(orig, encoding="utf-8")
    ns = _exec_script(script, with_edit_mode=True)
    fig = ns["fig"]
    ax = ns["ax"]
    assert ax.texts[0].get_text() == "Literal"

    session = edit(fig, block=False, open_browser=False)
    auth = {"X-Plotato-Token": session.token}
    try:
        # Stage both a source rewrite and a sidecar write
        st, _ = _http_req(
            f"{session.base_url}/api/update",
            method="POST",
            headers=auth,
            payload={
                "updates": [
                    {"artist_id": "ax0_text_0", "changes": {"text": "Changed Literal"}},
                    {"artist_id": "ax0_text_1", "changes": {"text": "Dynamic Sidecar"}},
                ]
            },
        )
        assert st == 200
        # Live Python proxy synced immediately
        assert ax.texts[0].get_text() == "Changed Literal"

        # Inject write failure on the second file (sidecar) -> source must roll back verbatim
        real_atomic = storage_mod.atomic_write_bytes
        calls = {"n": 0}

        def _fail_second(path: Path, data: bytes, *, mode: int | None = None) -> Any:
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("Simulated disk full on sidecar")
            return real_atomic(path, data, mode=mode)

        monkeypatch.setattr(storage_mod, "atomic_write_bytes", _fail_second)
        st, err = _http_req(
            f"{session.base_url}/api/save",
            method="POST",
            headers=auth,
            payload={"mode": "code"},
        )
        assert st == 500
        assert isinstance(err, dict) and "error" in err
        assert script.read_text(encoding="utf-8") == orig
        assert not script.with_suffix(".tweaks.json").exists()

        # Restore writer -> Save succeeds -> Undo restores disk, live figure, proxies, and Reset baseline
        monkeypatch.setattr(storage_mod, "atomic_write_bytes", real_atomic)
        st, saved = _http_req(
            f"{session.base_url}/api/save",
            method="POST",
            headers=auth,
            payload={"mode": "code"},
        )
        assert st == 200 and isinstance(saved, dict) and saved["can_undo"] is True
        assert "Changed Literal" in script.read_text(encoding="utf-8")

        st, undone = _http_req(
            f"{session.base_url}/api/undo", method="POST", headers=auth, payload={}
        )
        assert st == 200 and isinstance(undone, dict) and undone["can_undo"] is False
        assert script.read_text(encoding="utf-8") == orig
        assert not script.with_suffix(".tweaks.json").exists()
        assert ax.texts[0].get_text() == "Literal"
        # Reset after Undo keeps restored baseline (not the undone save!)
        st, rst = _http_req(
            f"{session.base_url}/api/reset", method="POST", headers=auth, payload={}
        )
        assert st == 200 and isinstance(rst, dict)
        assert "Literal" in rst["svg"] and "Changed Literal" not in rst["svg"]
    finally:
        session.stop()


def test_sidecar_replay_arrowless_annotation_custom_gid_and_ambiguous_rejection(
    tmp_path: Path,
) -> None:
    script = tmp_path / "replay_binding.py"
    script.write_text(
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 3.0], [0.0, 3.0])\n"
        "ax.annotate('Arrowless', xy=(1.0, 1.0))\n"
        "ax.text(2.0, 2.0, 'After Arrowless')\n"
        "ax.text(0.5, 2.5, 'Custom Label', gid='custom_lbl')\n",
        encoding="utf-8",
    )
    ns = _exec_script(script, with_edit_mode=True)
    fig = ns["fig"]
    # Captured IDs: ax0_annotate_0 (arrowless, index 0), ax0_text_0 (index 1), custom_lbl (index 2)
    assert {"ax0_annotate_0", "ax0_text_0", "custom_lbl"} <= set(fig._tracked_artists)

    sidecar = script.with_suffix(".tweaks.json")
    plan = plan_rewrites(
        fig._tracked_artists,
        {
            "ax0_text_0": {"text": "Moved After Arrowless", "x": 2.2},
            "custom_lbl": {"text": "Updated Custom", "color": "#dc2626"},
        },
        default_sidecar_path=sidecar,
        force_sidecar=True,
    )
    sidecar.write_text(plan.sidecar_updated, encoding="utf-8")

    # Replay on a fresh UNCAPTURED figure (edit mode OFF)
    fig2, ax2 = plt.subplots()
    ax2.plot([0.0, 3.0], [0.0, 3.0])
    ax2.annotate("Arrowless", xy=(1.0, 1.0))
    ax2.text(2.0, 2.0, "After Arrowless")
    ax2.text(0.5, 2.5, "Custom Label", gid="custom_lbl")
    applied = apply_tweaks(fig2, sidecar)
    assert applied == 2
    anns = json.loads(fig2.to_json())["axes"][0]["annotations"]
    assert anns[0]["text"] == "Arrowless"
    assert anns[1]["text"] == "Moved After Arrowless"
    assert anns[1]["x"] == pytest.approx(2.2)
    assert anns[2]["text"] == "Updated Custom"

    # Ambiguous custom ID with NO binding must be skipped explicitly, never editing wrong artist
    bad_sidecar = tmp_path / "ambiguous.tweaks.json"
    bad_sidecar.write_text(
        json.dumps(
            {
                "version": 1,
                "tweaks": {
                    "mystery_gid": {
                        "kind": "text",
                        "axes_id": 0,
                        "changes": {"text": "MUST NOT OVERWRITE"},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    applied_bad = apply_tweaks(fig2, bad_sidecar)
    assert applied_bad == 0
    assert any(
        item.get("artist_id") == "mystery_gid"
        for item in getattr(fig2, "_last_tweaks_skipped", [])
    )
    anns_after = json.loads(fig2.to_json())["axes"][0]["annotations"]
    assert all(a["text"] != "MUST NOT OVERWRITE" for a in anns_after)


def test_shared_helper_call_and_kwargs_unpacking_route_to_tweaks(
    tmp_path: Path,
) -> None:
    script = tmp_path / "helper_kwargs.py"
    script.write_text(
        "import plotato as plt\n"
        "def add_tag(ax, x, y, label):\n"
        "    ax.text(x, y, label)\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 2.0], [0.0, 2.0])\n"
        "add_tag(ax, 0.5, 0.5, 'Tag 1')\n"
        "add_tag(ax, 1.5, 1.5, 'Tag 2')\n"
        "extra = {'color': '#111827'}\n"
        "ax.text(1.0, 1.0, 'Unpacked', gid='kw_lbl', **extra)\n",
        encoding="utf-8",
    )
    ns = _exec_script(script, with_edit_mode=True)
    fig = ns["fig"]

    # Editing one call from helper-called-twice must route to sidecar (not corrupt helper)
    plan = plan_rewrites(
        fig._tracked_artists,
        {
            "ax0_text_0": {"fontsize": 12.0},
            "kw_lbl": {"color": "#dc2626"},
        },
    )
    assert "ax0_text_0" in plan.sidecar_tweaks
    assert "kw_lbl" in plan.sidecar_tweaks
    assert script.resolve() not in plan.source_rewrites


def test_file_fidelity_crlf_permissions_and_multiline_pair_comments(
    tmp_path: Path,
) -> None:
    script = tmp_path / "crlf_exec.py"
    orig_lf = (
        "#!/usr/bin/env python3\n"
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 2.0], [0.0, 2.0])\n"
        "ax.annotate(\n"
        "    'Pin',\n"
        "    xy=(1.0, 1.0),\n"
        "    xytext=(\n"
        "        0.8,  # x inline comment\n"
        "        1.9,  # y inline comment\n"
        "    ),\n"
        "    arrowprops={'color': '#111827'},\n"
        ")\n"
    )
    orig_crlf = orig_lf.replace("\n", "\r\n").encode("utf-8")
    script.write_bytes(orig_crlf)
    os.chmod(script, 0o755)

    ns = _exec_script(script, with_edit_mode=True)
    session = edit(ns["fig"], block=False, open_browser=False)
    auth = {"X-Plotato-Token": session.token}
    try:
        st, _ = _http_req(
            f"{session.base_url}/api/update",
            method="POST",
            headers=auth,
            payload={
                "artist_id": "ax0_annotate_0",
                "changes": {"xytext": [1.25, 1.75]},
            },
        )
        assert st == 200
        st, _ = _http_req(
            f"{session.base_url}/api/save",
            method="POST",
            headers=auth,
            payload={"mode": "code"},
        )
        assert st == 200
    finally:
        session.stop()

    raw_after = script.read_bytes()
    assert b"\r\n" in raw_after
    assert b"\n" not in raw_after.replace(b"\r\n", b"")
    text_after = raw_after.decode("utf-8")
    assert "1.25,  # x inline comment" in text_after
    assert "1.75,  # y inline comment" in text_after
    assert (os.stat(script).st_mode & 0o777) == 0o755


def test_tweak_persistence_superseding_malformed_json_and_no_destination(
    tmp_path: Path,
) -> None:
    script = tmp_path / "supersede_demo.py"
    script.write_text(
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 2.0], [0.0, 2.0])\n"
        "ax.text(1.0, 1.0, 'Title', fontsize=10.0)\n",
        encoding="utf-8",
    )
    sidecar = script.with_suffix(".tweaks.json")
    # Pre-existing sidecar with fontsize=14.0 and color="#2563eb"
    sidecar.write_text(
        json.dumps(
            {
                "version": 1,
                "tweaks": {
                    "ax0_text_0": {
                        "kind": "text",
                        "axes_id": 0,
                        "changes": {"fontsize": 14.0, "color": "#2563eb"},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    ns = _exec_script(script, with_edit_mode=True)
    # Later code save updates fontsize to 12.0 -> sidecar MUST prune superseded fontsize!
    plan = plan_rewrites(
        ns["fig"]._tracked_artists,
        {"ax0_text_0": {"fontsize": 12.0}},
        default_sidecar_path=sidecar,
    )
    assert plan.sidecar_updated is not None
    updated_sc = json.loads(plan.sidecar_updated)
    assert "fontsize" not in updated_sc["tweaks"]["ax0_text_0"]["changes"]
    assert updated_sc["tweaks"]["ax0_text_0"]["changes"]["color"] == "#2563eb"

    # Malformed existing sidecar JSON must raise ValueError instead of silently resetting
    sidecar.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed JSON"):
        plan_rewrites(
            ns["fig"]._tracked_artists,
            {"ax0_text_0": {"fontsize": 12.0}},
            default_sidecar_path=sidecar,
        )

    # Saving an uncaptured figure with NO destination path must return 400 (never fake success)
    fig_nodest, ax_nd = plt.subplots()
    ax_nd.plot([0.0, 1.0], [0.0, 1.0])
    ax_nd.text(0.5, 0.5, "Orphan")
    sess_nd = EditorSession(fig_nodest, script_path=None).start(open_browser=False)
    auth_nd = {"X-Plotato-Token": sess_nd.token}
    try:
        st, _ = _http_req(
            f"{sess_nd.base_url}/api/update",
            method="POST",
            headers=auth_nd,
            payload={"artist_id": "ax0_text_0", "changes": {"text": "Changed"}},
        )
        assert st == 200
        st, err_nd = _http_req(
            f"{sess_nd.base_url}/api/save",
            method="POST",
            headers=auth_nd,
            payload={"mode": "code"},
        )
        assert st == 400
        assert isinstance(err_nd, dict) and "error" in err_nd
    finally:
        sess_nd.stop()


def test_numeric_precision_tiny_floats_and_transactional_validation(
    tmp_path: Path,
) -> None:
    script = tmp_path / "tiny_scale.py"
    script.write_text(
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1e-5], [0.0, 1e-5])\n"
        "ax.set_xlim(0.0, 1e-5)\n"
        "ax.text(1e-6, 1e-6, 'Micro')\n",
        encoding="utf-8",
    )
    ns = _exec_script(script, with_edit_mode=True)
    fig = ns["fig"]

    plan = plan_rewrites(fig._tracked_artists, {"ax0_text_0": {"x": 2e-6, "y": 3.5e-6}})
    updated = plan.source_rewrites[script.resolve()].updated_text
    assert "ax.text(2e-06, 3.5e-06, 'Micro')" in updated

    session = edit(fig, block=False, open_browser=False)
    auth = {"X-Plotato-Token": session.token}
    try:
        # Invalid null, NaN-string, and collapsed bounds rejected cleanly (400) without poisoning state
        for bad_changes in (
            {"artist_id": "ax0_text_0", "changes": {"fontsize": None}},
            {"artist_id": "ax0_xlim", "changes": {"xlim": [1.0, 1.0]}},
            {"artist_id": "ax0_text_0", "changes": {"ha": "diagonal"}},
        ):
            st, _ = _http_req(
                f"{session.base_url}/api/update",
                method="POST",
                headers=auth,
                payload=bad_changes,
            )
            assert st == 400

        # Subsequent valid update still succeeds cleanly
        st, ok = _http_req(
            f"{session.base_url}/api/update",
            method="POST",
            headers=auth,
            payload={"artist_id": "ax0_text_0", "changes": {"x": 2e-6}},
        )
        assert st == 200 and isinstance(ok, dict)
        assert ok["dirty_changes"]["ax0_text_0"]["x"] == pytest.approx(2e-6)
    finally:
        session.stop()


def test_transforms_log_inverted_offset_points_and_center_arrow_alignment() -> None:
    from plotato._editor_geometry import serialize_editor_artists

    with edit_mode(True):
        fig, (ax_log, ax_inv) = plt.subplots(1, 2)
        ax_log.plot([1.0, 100.0], [1.0, 100.0])
        ax_log.set_xscale("log")
        ax_log.set_xlim(1.0, 100.0)
        ax_log.set_ylim(0.0, 100.0)
        ax_log.text(10.0, 50.0, "MidLog", gid="mid_log")
        ax_log.annotate(
            "OffsetNote",
            xy=(10.0, 50.0),
            xytext=(12.0, -8.0),
            textcoords="offset points",
            arrowprops={"color": "#111827"},
            gid="off_ann",
        )

        ax_inv.plot([0.0, 10.0], [0.0, 10.0])
        ax_inv.set_xlim(10.0, 0.0)
        ax_inv.text(2.5, 5.0, "InvTxt", gid="inv_txt")

    layout_doc = json.loads(fig.layout_json())
    axes_by_id = {int(a["axes_id"]): a for a in layout_doc["axes"]}
    artists = serialize_editor_artists(fig, layout_doc=layout_doc)
    art_by_id = {a["artist_id"]: a for a in artists}

    # Log axis: x=10 in [1, 100] projects to exact midpoint of plot box!
    pb_log = axes_by_id[0]["plot_box"]
    expected_log_x = pb_log["x"] + 0.5 * pb_log["width"]
    assert art_by_id["mid_log"]["geometry"]["x_pt"] == pytest.approx(
        expected_log_x, abs=1.0
    )

    # Inverted axis: xlim=(10, 0) keeps inverted order and projects x=2.5 to 75% width!
    pb_inv = axes_by_id[1]["plot_box"]
    expected_inv_x = pb_inv["x"] + 0.75 * pb_inv["width"]
    assert art_by_id["inv_txt"]["geometry"]["x_pt"] == pytest.approx(
        expected_inv_x, abs=1.0
    )
    assert art_by_id["inv_txt"]["geometry"]["invert_x"] is True

    # Offset points + center alignment on arrow annotation work without serde errors
    assert art_by_id["off_ann"]["geometry"]["coord_space"] == "offset_points"
    session = edit(fig, block=False, open_browser=False)
    auth = {"X-Plotato-Token": session.token}
    try:
        st, upd = _http_req(
            f"{session.base_url}/api/update",
            method="POST",
            headers=auth,
            payload={
                "artist_id": "off_ann",
                "changes": {"xytext": [18.0, -4.0], "ha": "center"},
            },
        )
        assert st == 200 and isinstance(upd, dict)
        assert "<svg" in upd["svg"]
    finally:
        session.stop()


def test_session_lifetime_reopen_launch_error_and_thread_safe_suspend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import concurrent.futures

    # Launch failure stops server cleanly
    fig, ax = plt.subplots()
    ax.plot([0.0, 1.0], [0.0, 1.0])
    monkeypatch.setattr(
        "webbrowser.open",
        lambda _url: (_ for _ in ()).throw(RuntimeError("browser boom")),
    )
    with pytest.raises(RuntimeError, match="browser boom"):
        edit(fig, block=False, open_browser=True, backend="web")
    assert getattr(fig, "_editor_session", None) is None

    # Reopening on an already-editing figure stops the prior session cleanly
    sess1 = edit(fig, block=False, open_browser=False, backend="web")
    assert sess1.is_running
    sess2 = edit(fig, block=False, open_browser=False, backend="web")
    try:
        assert not sess1.is_running
        assert sess2.is_running
    finally:
        sess2.stop()

    # Thread-safe edit_mode(False) does NOT mutate os.environ["PLOTATO_EDIT"]
    monkeypatch.setenv("PLOTATO_EDIT", "1")
    observed_env: list[str | None] = []

    def _worker() -> None:
        with edit_mode(False):
            observed_env.append(os.environ.get("PLOTATO_EDIT"))
            f_inner, a_inner = plt.subplots()
            a_inner.text(0.5, 0.5, "Suspended")
            assert f_inner._tracked_artists == {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_worker) for _ in range(4)]
        for fut in futs:
            fut.result()
    assert all(v == "1" for v in observed_env)


def test_symlink_destination_rejected_and_zero_allocation_default(
    tmp_path: Path,
) -> None:
    real_target = tmp_path / "real_target.py"
    real_target.write_text("# real\n", encoding="utf-8")
    link_script = tmp_path / "link_script.py"
    link_script.symlink_to(real_target)

    # Even if a symlink is passed as script_path, sidecar/source writes through symlinks are blocked
    fig_s, ax_s = plt.subplots()
    ax_s.plot([0.0, 1.0], [0.0, 1.0])
    ax_s.text(0.5, 0.5, "Sym")
    sidecar_link = tmp_path / "plain_demo.tweaks.json"
    sidecar_link.symlink_to(real_target)
    plain_script = tmp_path / "plain_demo.py"
    plain_script.write_text("import plotato as plt\n", encoding="utf-8")

    sess = edit(fig_s, block=False, open_browser=False, script_path=plain_script)
    auth = {"X-Plotato-Token": sess.token}
    try:
        st, _ = _http_req(
            f"{sess.base_url}/api/update",
            method="POST",
            headers=auth,
            payload={"artist_id": "ax0_text_0", "changes": {"text": "Blocked"}},
        )
        assert st == 200
        st, err = _http_req(
            f"{sess.base_url}/api/save",
            method="POST",
            headers=auth,
            payload={"mode": "sidecar"},
        )
        assert st == 403
        assert isinstance(err, dict) and "symlink" in err.get("error", "").lower()
        assert real_target.read_text(encoding="utf-8") == "# real\n"
    finally:
        sess.stop()

    # Default non-edit path allocates tracking stores lazily
    fig_z, ax_z = plt.subplots()
    ax_z.plot([0.0, 1.0], [0.0, 1.0])
    ax_z.format(title="Fast", xlabel="X", ylabel="Y", xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    for i in range(25):
        ax_z.text(0.01 * i, 0.5, f"L{i}")
    assert fig_z._tracked_artists_store is None
    assert fig_z._tracked_artist_seq is None
    assert fig_z._captured_file_snapshots is None
    assert fig_z._tracked_artists == {}


# ---------------------------------------------------------------------------
# 6. Round 2 Regression Suite (Blockers 1-4 & Majors 1-8)
# ---------------------------------------------------------------------------


def test_b1_missing_col_dynamic_competing_branch_routes_to_tweaks(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    script = tmp_path / "cond_branch.py"
    orig = (
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "flag, x, y, label = True, 0.1, 0.2, 'same'\n"
        "ax.text(x, y, label) if flag else ax.text(0.1, 0.2, 'same')\n"
    )
    script.write_text(orig, encoding="utf-8")
    ns = _exec_script(script, with_edit_mode=True)
    fig = ns["fig"]
    for art in fig._tracked_artists.values():
        if art.provenance is not None:
            art.provenance = replace(
                art.provenance, col_offset=None, end_col_offset=None
            )

    plan = plan_rewrites(fig._tracked_artists, {"ax0_text_0": {"text": "changed"}})
    assert script.resolve() not in plan.source_rewrites
    assert "ax0_text_0" in plan.sidecar_tweaks


def test_b2_shared_format_helper_routes_to_tweaks(tmp_path: Path) -> None:
    script = tmp_path / "shared_format.py"
    script.write_text(
        "import plotato as plt\n"
        "def style_ax(ax):\n"
        "    ax.format(title='same')\n"
        "fig, (ax0, ax1) = plt.subplots(1, 2)\n"
        "ax0.plot([0.0, 1.0], [0.0, 1.0])\n"
        "ax1.plot([0.0, 1.0], [0.0, 1.0])\n"
        "style_ax(ax0)\n"
        "style_ax(ax1)\n",
        encoding="utf-8",
    )
    ns = _exec_script(script, with_edit_mode=True)
    fig = ns["fig"]
    plan = plan_rewrites(fig._tracked_artists, {"ax0_title": {"text": "Only Left"}})
    assert script.resolve() not in plan.source_rewrites
    assert "ax0_title" in plan.sidecar_tweaks


def test_b4_sidecar_insertion_replays_by_persisted_identity_and_skips_ambiguous(
    tmp_path: Path,
) -> None:
    script = tmp_path / "insert_replay.py"
    script.write_text(
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "ax.text(0.2, 0.2, 'a')\n"
        "ax.text(0.5, 0.5, 'b')\n",
        encoding="utf-8",
    )
    ns = _exec_script(script, with_edit_mode=True)
    sidecar = script.with_suffix(".tweaks.json")
    plan = plan_rewrites(
        ns["fig"]._tracked_artists,
        {
            "ax0_text_0": {"text": "changed"},
            "ax0_text_1": {"text": "new"},
        },
        default_sidecar_path=sidecar,
        force_sidecar=True,
    )
    sidecar.write_text(plan.sidecar_updated, encoding="utf-8")

    # Replay after inserting a preceding text -> must yield ['added', 'changed', 'new']
    fig2, ax2 = plt.subplots()
    ax2.plot([0.0, 1.0], [0.0, 1.0])
    ax2.text(0.1, 0.1, "added")
    ax2.text(0.2, 0.2, "a")
    ax2.text(0.5, 0.5, "b")
    assert apply_tweaks(fig2, sidecar) == 2
    texts = [a["text"] for a in json.loads(fig2.to_json())["axes"][0]["annotations"]]
    assert texts == ["added", "changed", "new"]

    # Ambiguous duplicate candidates when shifted -> skipped safely without misapplying
    fig3, ax3 = plt.subplots()
    ax3.plot([0.0, 1.0], [0.0, 1.0])
    ax3.text(0.1, 0.1, "added")
    ax3.text(0.2, 0.2, "a")
    ax3.text(0.2, 0.2, "a")
    apply_tweaks(fig3, sidecar)
    texts3 = [a["text"] for a in json.loads(fig3.to_json())["axes"][0]["annotations"]]
    assert texts3 == ["added", "a", "a"]
    assert any(
        s.get("artist_id") == "ax0_text_0"
        for s in getattr(fig3, "_last_tweaks_skipped", [])
    )


def test_b3_undo_while_dirty_rejected_with_409(tmp_path: Path) -> None:
    script = tmp_path / "dirty_undo.py"
    orig = (
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "ax.text(0.5, 0.5, 'one')\n"
    )
    script.write_text(orig, encoding="utf-8")
    ns = _exec_script(script, with_edit_mode=True)
    session = edit(ns["fig"], block=False, open_browser=False)
    auth = {"X-Plotato-Token": session.token}
    try:
        st, _ = _http_req(
            f"{session.base_url}/api/update",
            method="POST",
            headers=auth,
            payload={"artist_id": "ax0_text_0", "changes": {"text": "two"}},
        )
        assert st == 200
        st, _ = _http_req(
            f"{session.base_url}/api/save",
            method="POST",
            headers=auth,
            payload={"mode": "code"},
        )
        assert st == 200
        assert "'two'" in script.read_text(encoding="utf-8")

        # Apply newer unsaved edit "three" -> Undo MUST reject with 409
        st, _ = _http_req(
            f"{session.base_url}/api/update",
            method="POST",
            headers=auth,
            payload={"artist_id": "ax0_text_0", "changes": {"text": "three"}},
        )
        assert st == 200
        st, err = _http_req(
            f"{session.base_url}/api/undo", method="POST", headers=auth, payload={}
        )
        assert st == 409
        assert isinstance(err, dict) and err.get("conflict") is True
        assert "'two'" in script.read_text(encoding="utf-8")

        # After resetting unsaved work, Undo restores "one" cleanly
        st, _ = _http_req(
            f"{session.base_url}/api/reset", method="POST", headers=auth, payload={}
        )
        assert st == 200
        st, _ = _http_req(
            f"{session.base_url}/api/undo", method="POST", headers=auth, payload={}
        )
        assert st == 200
        assert script.read_text(encoding="utf-8") == orig
    finally:
        session.stop()


def test_major1_and_major2_blank_line_conflict_and_inode_swap_detection(
    tmp_path: Path,
) -> None:
    script = tmp_path / "blank_and_inode.py"
    orig = (
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "ax.text(0.5, 0.5, 'Alpha')\n"
    )
    script.write_text(orig, encoding="utf-8")
    ns = _exec_script(script, with_edit_mode=True)
    session = edit(ns["fig"], block=False, open_browser=False)
    auth = {"X-Plotato-Token": session.token}
    try:
        st, _ = _http_req(
            f"{session.base_url}/api/update",
            method="POST",
            headers=auth,
            payload={"artist_id": "ax0_text_0", "changes": {"text": "Beta"}},
        )
        assert st == 200
        # External blank-line insertion MUST return 409 before planning (no tweaks written!)
        script.write_text("\n" + orig, encoding="utf-8")
        st, err = _http_req(
            f"{session.base_url}/api/save",
            method="POST",
            headers=auth,
            payload={"mode": "code"},
        )
        assert st == 409 and isinstance(err, dict) and err.get("conflict") is True
        assert not script.with_suffix(".tweaks.json").exists()
        st, state = _http_req(f"{session.base_url}/api/state", headers=auth)
        assert (
            st == 200
            and isinstance(state, dict)
            and "ax0_text_0" in state["dirty_changes"]
        )
    finally:
        session.stop()

    # Identical-bytes replacement with a different inode MUST be detected on Save AND on Undo
    script.write_text(orig, encoding="utf-8")
    ns2 = _exec_script(script, with_edit_mode=True)
    session2 = edit(ns2["fig"], block=False, open_browser=False)
    auth2 = {"X-Plotato-Token": session2.token}
    try:
        st, _ = _http_req(
            f"{session2.base_url}/api/update",
            method="POST",
            headers=auth2,
            payload={"artist_id": "ax0_text_0", "changes": {"text": "Gamma"}},
        )
        assert st == 200
        # Replace with a brand-new inode containing identical bytes
        replacement = tmp_path / "swap_tmp.py"
        replacement.write_text(orig, encoding="utf-8")
        os.replace(replacement, script)
        st, err_ino = _http_req(
            f"{session2.base_url}/api/save",
            method="POST",
            headers=auth2,
            payload={"mode": "code"},
        )
        assert (
            st == 409 and isinstance(err_ino, dict) and err_ino.get("conflict") is True
        )
    finally:
        session2.stop()

    # Normal save, then identical-bytes inode swap -> Undo MUST return 409
    script.write_text(orig, encoding="utf-8")
    ns3 = _exec_script(script, with_edit_mode=True)
    session3 = edit(ns3["fig"], block=False, open_browser=False)
    auth3 = {"X-Plotato-Token": session3.token}
    try:
        st, _ = _http_req(
            f"{session3.base_url}/api/update",
            method="POST",
            headers=auth3,
            payload={"artist_id": "ax0_text_0", "changes": {"text": "Delta"}},
        )
        assert st == 200
        st, _ = _http_req(
            f"{session3.base_url}/api/save",
            method="POST",
            headers=auth3,
            payload={"mode": "code"},
        )
        assert st == 200
        saved_bytes = script.read_bytes()
        rep2 = tmp_path / "swap_undo.py"
        rep2.write_bytes(saved_bytes)
        os.replace(rep2, script)
        st, err_u = _http_req(
            f"{session3.base_url}/api/undo", method="POST", headers=auth3, payload={}
        )
        assert st == 409 and isinstance(err_u, dict) and err_u.get("conflict") is True
    finally:
        session3.stop()


def test_major3_complete_live_proxy_and_axes_restoration_on_undo_reset_and_failed_batch(
    tmp_path: Path,
) -> None:
    script = tmp_path / "restore_live.py"
    script.write_text(
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([1.0, 10.0], [0.0, 1.0])\n"
        "ax.set_xlim(1.0, 10.0)\n"
        "ax.text(5.0, 0.5, 'DefaultSize')\n",
        encoding="utf-8",
    )
    ns = _exec_script(script, with_edit_mode=True)
    fig, ax = ns["fig"], ns["ax"]
    orig_fs = ax.texts[0].get_fontsize()
    assert ax.get_xlim() == pytest.approx((1.0, 10.0))

    session = edit(fig, block=False, open_browser=False)
    auth = {"X-Plotato-Token": session.token}
    try:
        # 1. Failed batch after mutating xlim (with inversion) + fontsize must roll back live proxies
        st, _ = _http_req(
            f"{session.base_url}/api/update",
            method="POST",
            headers=auth,
            payload={
                "updates": [
                    {"artist_id": "ax0_xlim", "changes": {"xlim": [20.0, 10.0]}},
                    {"artist_id": "ax0_text_0", "changes": {"fontsize": 33.0}},
                    {"artist_id": "ax0_text_0", "changes": {"ha": "invalid_align"}},
                ]
            },
        )
        assert st == 400
        assert ax.get_xlim() == pytest.approx((1.0, 10.0))
        assert ax._invert_x is False
        assert ax.texts[0].get_fontsize() == pytest.approx(orig_fs)

        # 2. Valid edit -> Reset restores both xlim/inversion and default fontsize
        st, _ = _http_req(
            f"{session.base_url}/api/update",
            method="POST",
            headers=auth,
            payload={
                "updates": [
                    {"artist_id": "ax0_xlim", "changes": {"xlim": [20.0, 10.0]}},
                    {"artist_id": "ax0_text_0", "changes": {"fontsize": 33.0}},
                ]
            },
        )
        assert st == 200
        assert ax.get_xlim() == pytest.approx((20.0, 10.0))
        assert ax.texts[0].get_fontsize() == pytest.approx(33.0)

        st, _ = _http_req(
            f"{session.base_url}/api/reset", method="POST", headers=auth, payload={}
        )
        assert st == 200
        assert ax.get_xlim() == pytest.approx((1.0, 10.0))
        assert ax._invert_x is False
        assert ax.texts[0].get_fontsize() == pytest.approx(orig_fs)

        # 3. Valid edit -> Save -> Undo restores both xlim/inversion and default fontsize
        st, _ = _http_req(
            f"{session.base_url}/api/update",
            method="POST",
            headers=auth,
            payload={
                "updates": [
                    {"artist_id": "ax0_xlim", "changes": {"xlim": [20.0, 10.0]}},
                    {"artist_id": "ax0_text_0", "changes": {"fontsize": 33.0}},
                ]
            },
        )
        assert st == 200
        st, _ = _http_req(
            f"{session.base_url}/api/save",
            method="POST",
            headers=auth,
            payload={"mode": "code"},
        )
        assert st == 200
        st, _ = _http_req(
            f"{session.base_url}/api/undo", method="POST", headers=auth, payload={}
        )
        assert st == 200
        assert ax.get_xlim() == pytest.approx((1.0, 10.0))
        assert ax._invert_x is False
        assert ax.texts[0].get_fontsize() == pytest.approx(orig_fs)
    finally:
        session.stop()


def test_major4_offset_annotation_sidecar_replay_converts_points(
    tmp_path: Path,
) -> None:
    script = tmp_path / "offset_replay.py"
    script.write_text(
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "ax.set_xlim(0.0, 1.0)\n"
        "ax.set_ylim(0.0, 1.0)\n"
        "ax.annotate('Note', xy=(0.5, 0.5), xytext=(10.0, 10.0), textcoords='offset points', arrowprops={'color': '#111827'})\n",
        encoding="utf-8",
    )
    ns = _exec_script(script, with_edit_mode=True)
    sidecar = script.with_suffix(".tweaks.json")
    plan = plan_rewrites(
        ns["fig"]._tracked_artists,
        {"ax0_annotate_0": {"xytext": [15.0, 25.0]}},
        default_sidecar_path=sidecar,
        force_sidecar=True,
    )
    sidecar.write_text(plan.sidecar_updated, encoding="utf-8")

    # Replay on an uncaptured figure -> (15, 25) pt offset converts to data near (0.5, 0.5), NOT (15, 25)!
    fig2, ax2 = plt.subplots()
    ax2.plot([0.0, 1.0], [0.0, 1.0])
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.annotate(
        "Note",
        xy=(0.5, 0.5),
        xytext=(10.0, 10.0),
        textcoords="offset points",
        arrowprops={"color": "#111827"},
    )
    assert apply_tweaks(fig2, sidecar) == 1
    arr = json.loads(fig2.to_json())["axes"][0]["patches"][0]["Arrow"]
    xyt = arr["xytext"]
    assert 0.51 < xyt[0] < 0.75, f"expected point-offset data x, got {xyt}"
    assert 0.52 < xyt[1] < 0.85, f"expected point-offset data y, got {xyt}"


def test_major5_reopen_editor_on_same_figure_after_save_succeeds(
    tmp_path: Path,
) -> None:
    script = tmp_path / "reopen_save.py"
    script.write_text(
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "ax.text(0.5, 0.5, 'First')\n",
        encoding="utf-8",
    )
    ns = _exec_script(script, with_edit_mode=True)
    fig = ns["fig"]

    s1 = edit(fig, block=False, open_browser=False)
    h1 = {"X-Plotato-Token": s1.token}
    try:
        st, _ = _http_req(
            f"{s1.base_url}/api/update",
            method="POST",
            headers=h1,
            payload={"artist_id": "ax0_text_0", "changes": {"text": "Second"}},
        )
        assert st == 200
        st, _ = _http_req(
            f"{s1.base_url}/api/save",
            method="POST",
            headers=h1,
            payload={"mode": "code"},
        )
        assert st == 200
    finally:
        s1.stop()

    # Reopen on the SAME figure -> must NOT report external_change or 409!
    s2 = edit(fig, block=False, open_browser=False)
    h2 = {"X-Plotato-Token": s2.token}
    try:
        st, state2 = _http_req(f"{s2.base_url}/api/state", headers=h2)
        assert st == 200 and isinstance(state2, dict)
        assert state2["external_change"] is False
        st, _ = _http_req(
            f"{s2.base_url}/api/update",
            method="POST",
            headers=h2,
            payload={"artist_id": "ax0_text_0", "changes": {"text": "Third"}},
        )
        assert st == 200
        st, _ = _http_req(
            f"{s2.base_url}/api/save",
            method="POST",
            headers=h2,
            payload={"mode": "code"},
        )
        assert st == 200
        assert "'Third'" in script.read_text(encoding="utf-8")
    finally:
        s2.stop()


def test_major7_and_major8_log_limits_rejected_and_launch_failures_cleaned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import plotato.viewer as viewer_mod

    # Major 7: negative/zero limits on a log axis must be rejected with 400
    with edit_mode(True):
        fig_l, ax_l = plt.subplots()
        ax_l.plot([1.0, 100.0], [1.0, 100.0])
        ax_l.set_xscale("log")
        ax_l.set_xlim(1.0, 100.0)
    sess_l = edit(fig_l, block=False, open_browser=False)
    auth_l = {"X-Plotato-Token": sess_l.token}
    try:
        st, err = _http_req(
            f"{sess_l.base_url}/api/update",
            method="POST",
            headers=auth_l,
            payload={"artist_id": "ax0_xlim", "changes": {"xlim": [-7.91, 108.91]}},
        )
        assert (
            st == 400
            and isinstance(err, dict)
            and "positive" in err.get("error", "").lower()
        )
    finally:
        sess_l.stop()

    # Major 8a: webbrowser.open returning False stops server and raises RuntimeError
    fig_b, ax_b = plt.subplots()
    ax_b.plot([0.0, 1.0], [0.0, 1.0])
    monkeypatch.setattr("webbrowser.open", lambda _url: False)
    with pytest.raises(RuntimeError, match="Failed to launch web browser"):
        edit(fig_b, block=False, open_browser=True, backend="web")
    assert getattr(fig_b, "_editor_session", None) is None

    # Major 8b: failed native spawn unlinks temporary FigureSpec JSON file
    created_tmps: list[str] = []
    real_mkstemp = viewer_mod.tempfile.mkstemp

    def _track_mkstemp(*args: Any, **kwargs: Any) -> tuple[int, str]:
        fd, p = real_mkstemp(*args, **kwargs)
        created_tmps.append(p)
        return (fd, p)

    monkeypatch.setattr(viewer_mod, "has_native_editor_display", lambda: True)
    monkeypatch.setattr(
        viewer_mod, "_find_native_viewer_binary", lambda: "/nonexistent/plotato-view"
    )
    monkeypatch.setattr(viewer_mod.tempfile, "mkstemp", _track_mkstemp)
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda *a, **kw: (_ for _ in ()).throw(OSError("spawn failed")),
    )
    with pytest.raises(OSError, match="spawn failed"):
        viewer_mod.launch_editor_window("{}", edit_port=12345, edit_token="tok")
    assert len(created_tmps) == 1
    assert not Path(created_tmps[0]).exists()


# ---------------------------------------------------------------------------
# 7. Round 3 Regression Suite (2 Blockers & 3 Majors)
# ---------------------------------------------------------------------------


def test_r3_b4_identical_copy_arrowless_xy_dup_gid_and_captured_insert(
    tmp_path: Path,
) -> None:
    # (a) Identical copy inserted at old slot -> ambiguous & skipped (hint must NOT bypass uniqueness)
    script = tmp_path / "b4_dup_copy.py"
    script.write_text(
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "ax.text(0.2, 0.2, 'one')\n"
        "ax.text(0.5, 0.5, 'two')\n",
        encoding="utf-8",
    )
    ns = _exec_script(script, with_edit_mode=True)
    sidecar = script.with_suffix(".tweaks.json")
    plan = plan_rewrites(
        ns["fig"]._tracked_artists,
        {"ax0_text_0": {"text": "changed"}, "ax0_text_1": {"text": "new"}},
        default_sidecar_path=sidecar,
        force_sidecar=True,
    )
    sidecar.write_text(plan.sidecar_updated, encoding="utf-8")

    fig_dup, ax_dup = plt.subplots()
    ax_dup.plot([0.0, 1.0], [0.0, 1.0])
    ax_dup.text(0.2, 0.2, "one")
    ax_dup.text(0.2, 0.2, "one")
    ax_dup.text(0.5, 0.5, "two")
    applied_dup = apply_tweaks(fig_dup, sidecar)
    assert applied_dup == 1
    texts_dup = [
        a["text"] for a in json.loads(fig_dup.to_json())["axes"][0]["annotations"]
    ]
    assert texts_dup == ["one", "one", "new"]
    assert any(
        s.get("artist_id") == "ax0_text_0"
        for s in getattr(fig_dup, "_last_tweaks_skipped", [])
    )

    # (b) Same-label arrowless annotation at a DIFFERENT xy must NOT match
    script_arr = tmp_path / "b4_arrowless.py"
    script_arr.write_text(
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 6.0], [0.0, 6.0])\n"
        "ax.annotate('Note', xy=(1.0, 1.0))\n",
        encoding="utf-8",
    )
    ns_arr = _exec_script(script_arr, with_edit_mode=True)
    sc_arr = script_arr.with_suffix(".tweaks.json")
    p_arr = plan_rewrites(
        ns_arr["fig"]._tracked_artists,
        {"ax0_annotate_0": {"text": "ChangedNote"}},
        default_sidecar_path=sc_arr,
        force_sidecar=True,
    )
    sc_arr.write_text(p_arr.sidecar_updated, encoding="utf-8")

    fig_arr2, ax_arr2 = plt.subplots()
    ax_arr2.plot([0.0, 6.0], [0.0, 6.0])
    ax_arr2.annotate("Note", xy=(5.0, 5.0))
    assert apply_tweaks(fig_arr2, sc_arr) == 0
    assert json.loads(fig_arr2.to_json())["axes"][0]["annotations"][0]["text"] == "Note"

    # (c) Duplicate custom gid on replay figure must be rejected as ambiguous
    script_gid = tmp_path / "b4_dup_gid.py"
    script_gid.write_text(
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "ax.text(0.2, 0.2, 'A', gid='tag')\n",
        encoding="utf-8",
    )
    ns_gid = _exec_script(script_gid, with_edit_mode=True)
    sc_gid = script_gid.with_suffix(".tweaks.json")
    p_gid = plan_rewrites(
        ns_gid["fig"]._tracked_artists,
        {"tag": {"text": "EditedTag"}},
        default_sidecar_path=sc_gid,
        force_sidecar=True,
    )
    sc_gid.write_text(p_gid.sidecar_updated, encoding="utf-8")

    fig_gid2, ax_gid2 = plt.subplots()
    ax_gid2.plot([0.0, 1.0], [0.0, 1.0])
    ax_gid2.text(0.2, 0.2, "A", gid="tag")
    ax_gid2.text(0.8, 0.8, "B", gid="tag")
    assert apply_tweaks(fig_gid2, sc_gid) == 0
    texts_gid = [
        a["text"] for a in json.loads(fig_gid2.to_json())["axes"][0]["annotations"]
    ]
    assert texts_gid == ["A", "B"]
    assert any(
        s.get("artist_id") == "tag"
        for s in getattr(fig_gid2, "_last_tweaks_skipped", [])
    )

    # (d) Captured-mode distinct insertion MUST yield ['added', 'changed', 'new']
    with edit_mode(True):
        fig_cap, ax_cap = plt.subplots()
        ax_cap.plot([0.0, 1.0], [0.0, 1.0])
        ax_cap.text(0.1, 0.1, "added")
        ax_cap.text(0.2, 0.2, "one")
        ax_cap.text(0.5, 0.5, "two")
    assert apply_tweaks(fig_cap, sidecar) == 2
    texts_cap = [
        a["text"] for a in json.loads(fig_cap.to_json())["axes"][0]["annotations"]
    ]
    assert texts_cap == ["added", "changed", "new"]


def test_r3_b2_shared_helper_across_two_figures_routes_to_tweaks(
    tmp_path: Path,
) -> None:
    script = tmp_path / "two_figs_helper.py"
    orig = (
        "import plotato as plt\n"
        "def style(ax):\n"
        "    ax.format(title='same')\n"
        "fig1, ax1 = plt.subplots()\n"
        "ax1.plot([0.0, 1.0], [0.0, 1.0])\n"
        "style(ax1)\n"
        "fig2, ax2 = plt.subplots()\n"
        "ax2.plot([0.0, 1.0], [0.0, 1.0])\n"
        "style(ax2)\n"
    )
    script.write_text(orig, encoding="utf-8")
    ns = _exec_script(script, with_edit_mode=True)
    fig1 = ns["fig1"]

    # Editing fig1's title must NOT rewrite the shared style() helper affecting fig2
    plan = plan_rewrites(fig1._tracked_artists, {"ax0_title": {"text": "edited"}})
    assert script.resolve() not in plan.source_rewrites
    assert "ax0_title" in plan.sidecar_tweaks


def test_r3_m1_mixed_source_and_tweak_save_and_two_step_save_replay(
    tmp_path: Path,
) -> None:
    # (a) Single mixed Save: dynamic x -> sidecar, literal text -> source
    script1 = tmp_path / "mixed_one_step.py"
    script1.write_text(
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "x = 0.1\n"
        "ax.text(x, 0.1, 'a')\n",
        encoding="utf-8",
    )
    ns1 = _exec_script(script1, with_edit_mode=True)
    sess1 = edit(ns1["fig"], block=False, open_browser=False)
    h1 = {"X-Plotato-Token": sess1.token}
    try:
        st, _ = _http_req(
            f"{sess1.base_url}/api/update",
            method="POST",
            headers=h1,
            payload={
                "artist_id": "ax0_text_0",
                "changes": {"x": 0.8, "text": "edited"},
            },
        )
        assert st == 200
        st, _ = _http_req(
            f"{sess1.base_url}/api/save",
            method="POST",
            headers=h1,
            payload={"mode": "code"},
        )
        assert st == 200
    finally:
        sess1.stop()

    assert "'edited'" in script1.read_text(encoding="utf-8")
    sc1 = script1.with_suffix(".tweaks.json")
    assert sc1.is_file()
    # Replay rewritten script uncaptured + apply_tweaks -> x MUST become 0.8!
    ns1_re = _exec_script(script1, with_edit_mode=False)
    assert apply_tweaks(ns1_re["fig"], sc1) == 1
    ann1 = json.loads(ns1_re["fig"].to_json())["axes"][0]["annotations"][0]
    assert ann1["text"] == "edited"
    assert ann1["x"] == pytest.approx(0.8)

    # (b) Two-step Save: first x=0.8 to tweaks, then text='edited' to code
    script2 = tmp_path / "mixed_two_step.py"
    script2.write_text(
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "x = 0.1\n"
        "ax.text(x, 0.1, 'a')\n",
        encoding="utf-8",
    )
    ns2 = _exec_script(script2, with_edit_mode=True)
    sess2 = edit(ns2["fig"], block=False, open_browser=False)
    h2 = {"X-Plotato-Token": sess2.token}
    try:
        st, _ = _http_req(
            f"{sess2.base_url}/api/update",
            method="POST",
            headers=h2,
            payload={"artist_id": "ax0_text_0", "changes": {"x": 0.8}},
        )
        assert st == 200
        st, _ = _http_req(
            f"{sess2.base_url}/api/save",
            method="POST",
            headers=h2,
            payload={"mode": "code"},
        )
        assert st == 200

        st, _ = _http_req(
            f"{sess2.base_url}/api/update",
            method="POST",
            headers=h2,
            payload={"artist_id": "ax0_text_0", "changes": {"text": "edited"}},
        )
        assert st == 200
        st, _ = _http_req(
            f"{sess2.base_url}/api/save",
            method="POST",
            headers=h2,
            payload={"mode": "code"},
        )
        assert st == 200
    finally:
        sess2.stop()

    sc2 = script2.with_suffix(".tweaks.json")
    ns2_re = _exec_script(script2, with_edit_mode=False)
    assert apply_tweaks(ns2_re["fig"], sc2) == 1
    ann2 = json.loads(ns2_re["fig"].to_json())["axes"][0]["annotations"][0]
    assert ann2["text"] == "edited"
    assert ann2["x"] == pytest.approx(0.8)


def test_r3_m2_chained_double_undo_and_failed_mixed_undo_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import plotato._editor_storage as storage_mod

    # (a) Save "two", Save "three", Undo #1 -> "two", Undo #2 -> "one"
    script = tmp_path / "double_undo.py"
    orig = (
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "ax.text(0.5, 0.5, 'one')\n"
    )
    script.write_text(orig, encoding="utf-8")
    ns = _exec_script(script, with_edit_mode=True)
    sess = edit(ns["fig"], block=False, open_browser=False)
    auth = {"X-Plotato-Token": sess.token}
    try:
        for val in ("two", "three"):
            st, _ = _http_req(
                f"{sess.base_url}/api/update",
                method="POST",
                headers=auth,
                payload={"artist_id": "ax0_text_0", "changes": {"text": val}},
            )
            assert st == 200
            st, _ = _http_req(
                f"{sess.base_url}/api/save",
                method="POST",
                headers=auth,
                payload={"mode": "code"},
            )
            assert st == 200
        assert "'three'" in script.read_text(encoding="utf-8")

        st, _ = _http_req(
            f"{sess.base_url}/api/undo", method="POST", headers=auth, payload={}
        )
        assert st == 200
        assert "'two'" in script.read_text(encoding="utf-8")

        st, _ = _http_req(
            f"{sess.base_url}/api/undo", method="POST", headers=auth, payload={}
        )
        assert st == 200
        assert script.read_text(encoding="utf-8") == orig
    finally:
        sess.stop()

    # (b) Mixed Save (source + sidecar), injected source failure on Undo -> rollback + retry succeeds
    script_m = tmp_path / "mixed_undo_retry.py"
    orig_m = (
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "x = 0.1\n"
        "ax.text(x, 0.1, 'one')\n"
    )
    script_m.write_text(orig_m, encoding="utf-8")
    ns_m = _exec_script(script_m, with_edit_mode=True)
    sess_m = edit(ns_m["fig"], block=False, open_browser=False)
    auth_m = {"X-Plotato-Token": sess_m.token}
    try:
        st, _ = _http_req(
            f"{sess_m.base_url}/api/update",
            method="POST",
            headers=auth_m,
            payload={"artist_id": "ax0_text_0", "changes": {"x": 0.8, "text": "two"}},
        )
        assert st == 200
        st, _ = _http_req(
            f"{sess_m.base_url}/api/save",
            method="POST",
            headers=auth_m,
            payload={"mode": "code"},
        )
        assert st == 200
        assert script_m.with_suffix(".tweaks.json").is_file()

        # Fail source rewrite during Undo (after sidecar is unlinked -> rollback recreates sidecar!)
        real_atomic = storage_mod.atomic_write_bytes

        def _fail_source(path: Path, data: bytes, *, mode: int | None = None) -> Any:
            if path == script_m.resolve():
                raise OSError("Simulated source restore error")
            return real_atomic(path, data, mode=mode)

        monkeypatch.setattr(storage_mod, "atomic_write_bytes", _fail_source)
        st, _ = _http_req(
            f"{sess_m.base_url}/api/undo", method="POST", headers=auth_m, payload={}
        )
        assert st == 500
        assert script_m.with_suffix(".tweaks.json").is_file()

        # Retry Undo after transient error clears -> MUST succeed (no false 409!)
        monkeypatch.setattr(storage_mod, "atomic_write_bytes", real_atomic)
        st, _ = _http_req(
            f"{sess_m.base_url}/api/undo", method="POST", headers=auth_m, payload={}
        )
        assert st == 200
        assert script_m.read_text(encoding="utf-8") == orig_m
        assert not script_m.with_suffix(".tweaks.json").exists()
    finally:
        sess_m.stop()


def test_r3_m3_auto_inversion_preserved_across_failed_batch_reset_and_undo(
    tmp_path: Path,
) -> None:
    # Untouched control: decreasing series followed by increasing series un-inverts automatically
    _, ax_ctrl = plt.subplots()
    ax_ctrl.plot([10.0, 5.0, 1.0], [1.0, 2.0, 3.0])
    ax_ctrl.plot([1.0, 5.0, 10.0], [3.0, 2.0, 1.0])
    expected_xlim = ax_ctrl.get_xlim()
    assert expected_xlim[0] < expected_xlim[1]

    def _run_case(action: str) -> tuple[float, float]:
        script = tmp_path / f"auto_inv_{action}.py"
        script.write_text(
            "import plotato as plt\n"
            "fig, ax = plt.subplots()\n"
            "ax.plot([10.0, 5.0, 1.0], [1.0, 2.0, 3.0])\n"
            "ax.text(5.0, 2.0, 'Label')\n",
            encoding="utf-8",
        )
        ns = _exec_script(script, with_edit_mode=True)
        fig, ax = ns["fig"], ns["ax"]
        assert ax._auto_inverted_x is True
        assert ax._user_invert_x is False

        sess = edit(fig, block=False, open_browser=False)
        auth = {"X-Plotato-Token": sess.token}
        try:
            if action == "failed_batch":
                st, _ = _http_req(
                    f"{sess.base_url}/api/update",
                    method="POST",
                    headers=auth,
                    payload={
                        "updates": [
                            {"artist_id": "ax0_text_0", "changes": {"text": "Temp"}},
                            {"artist_id": "ax0_text_0", "changes": {"ha": "invalid"}},
                        ]
                    },
                )
                assert st == 400
            elif action == "reset":
                st, _ = _http_req(
                    f"{sess.base_url}/api/update",
                    method="POST",
                    headers=auth,
                    payload={"artist_id": "ax0_text_0", "changes": {"text": "Temp"}},
                )
                assert st == 200
                st, _ = _http_req(
                    f"{sess.base_url}/api/reset",
                    method="POST",
                    headers=auth,
                    payload={},
                )
                assert st == 200
            else:
                st, _ = _http_req(
                    f"{sess.base_url}/api/update",
                    method="POST",
                    headers=auth,
                    payload={"artist_id": "ax0_text_0", "changes": {"text": "Saved"}},
                )
                assert st == 200
                st, _ = _http_req(
                    f"{sess.base_url}/api/save",
                    method="POST",
                    headers=auth,
                    payload={"mode": "code"},
                )
                assert st == 200
                st, _ = _http_req(
                    f"{sess.base_url}/api/undo", method="POST", headers=auth, payload={}
                )
                assert st == 200
        finally:
            sess.stop()

        assert ax._user_invert_x is False
        assert ax._auto_inverted_x is True
        ax.plot([1.0, 5.0, 10.0], [3.0, 2.0, 1.0])
        return ax.get_xlim()

    for act in ("failed_batch", "reset", "undo"):
        assert _run_case(act) == pytest.approx(expected_xlim)


# ---------------------------------------------------------------------------
# 8. Round 4 Regression Suite (3 Blockers & 1 Major)
# ---------------------------------------------------------------------------


def test_r4_b1_shared_helper_protected_after_multiline_collapse_both_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _run_mode(use_env: bool) -> None:
        script = tmp_path / f"shift_helper_{'env' if use_env else 'ctx'}.py"
        orig = (
            "import plotato as plt\n"
            "fig1, ax1 = plt.subplots()\n"
            "ax1.plot([0.0, 1.0], [0.0, 1.0])\n"
            "ax1.text(\n"
            "    0.2, 0.2, 'multi'\n"
            ")\n"
            "def style(ax):\n"
            "    ax.format(title='same')\n"
            "style(ax1)\n"
            "fig2, ax2 = plt.subplots()\n"
            "ax2.plot([0.0, 1.0], [0.0, 1.0])\n"
            "style(ax2)\n"
        )
        script.write_text(orig, encoding="utf-8")
        if use_env:
            monkeypatch.setenv("PLOTATO_EDIT", "1")
            ns = _exec_script(script, with_edit_mode=False)
            monkeypatch.delenv("PLOTATO_EDIT", raising=False)
        else:
            ns = _exec_script(script, with_edit_mode=True)

        fig1 = ns["fig1"]
        # Collapse the multiline text on fig1 by saving a text edit after replacing multiline call,
        # OR edit text + save via server where line shift moves style(ax) from line 8 to line 6.
        # First collapse lines 4-6 into a single line via a literal rewrite of text with a single-line script:
        sess = edit(fig1, block=False, open_browser=False)
        auth = {"X-Plotato-Token": sess.token}
        try:
            # First edit fig1 text spanning multiple lines (replace multiline string literal -> 1 line)
            st, _ = _http_req(
                f"{sess.base_url}/api/update",
                method="POST",
                headers=auth,
                payload={"artist_id": "ax0_text_0", "changes": {"text": "single"}},
            )
            assert st == 200
            st, _ = _http_req(
                f"{sess.base_url}/api/save",
                method="POST",
                headers=auth,
                payload={"mode": "code"},
            )
            assert st == 200

            # Now edit fig1's title -> MUST still detect shared helper across figures and route to tweaks!
            st, _ = _http_req(
                f"{sess.base_url}/api/update",
                method="POST",
                headers=auth,
                payload={"artist_id": "ax0_title", "changes": {"text": "edited"}},
            )
            assert st == 200
            st, saved = _http_req(
                f"{sess.base_url}/api/save",
                method="POST",
                headers=auth,
                payload={"mode": "code"},
            )
            assert st == 200 and isinstance(saved, dict)
            assert "ax.format(title='same')" in script.read_text(encoding="utf-8")
            assert script.with_suffix(".tweaks.json").is_file()
        finally:
            sess.stop()

    # Also test exact line-count reduction (multiline triple-quoted string collapsed to single line)
    script_ml = tmp_path / "collapse_lines.py"
    script_ml.write_text(
        "import plotato as plt\n"
        "fig1, ax1 = plt.subplots()\n"
        "ax1.plot([0.0, 1.0], [0.0, 1.0])\n"
        'ax1.text(0.2, 0.2, """line1\nline2""")\n'
        "def style(ax):\n"
        "    ax.format(title='same')\n"
        "style(ax1)\n"
        "fig2, ax2 = plt.subplots()\n"
        "ax2.plot([0.0, 1.0], [0.0, 1.0])\n"
        "style(ax2)\n",
        encoding="utf-8",
    )
    ns_ml = _exec_script(script_ml, with_edit_mode=True)
    sess_ml = edit(ns_ml["fig1"], block=False, open_browser=False)
    auth_ml = {"X-Plotato-Token": sess_ml.token}
    try:
        st, _ = _http_req(
            f"{sess_ml.base_url}/api/update",
            method="POST",
            headers=auth_ml,
            payload={"artist_id": "ax0_text_0", "changes": {"text": "one_line"}},
        )
        assert st == 200
        st, _ = _http_req(
            f"{sess_ml.base_url}/api/save",
            method="POST",
            headers=auth_ml,
            payload={"mode": "code"},
        )
        assert st == 200
        # Line 7 moved to line 6! Editing fig1's title must STILL route to tweaks!
        assert ns_ml["fig1"]._tracked_artists["ax0_title"].provenance.lineno == 6
        st, _ = _http_req(
            f"{sess_ml.base_url}/api/update",
            method="POST",
            headers=auth_ml,
            payload={"artist_id": "ax0_title", "changes": {"text": "edited"}},
        )
        assert st == 200
        st, _ = _http_req(
            f"{sess_ml.base_url}/api/save",
            method="POST",
            headers=auth_ml,
            payload={"mode": "code"},
        )
        assert st == 200
        assert "ax.format(title='same')" in script_ml.read_text(encoding="utf-8")
        assert script_ml.with_suffix(".tweaks.json").is_file()
    finally:
        sess_ml.stop()

    _run_mode(use_env=False)
    _run_mode(use_env=True)


def test_r4_b2_save_reconciliation_after_insertion_replay_preserves_unrelated_tweaks(
    tmp_path: Path,
) -> None:
    def _make_replayed_case(name: str) -> tuple[Path, Path, Any]:
        script = tmp_path / f"{name}.py"
        script.write_text(
            "import plotato as plt\n"
            "fig, ax = plt.subplots()\n"
            "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
            "ax.text(0.2, 0.2, 'one')\n"
            "ax.text(0.5, 0.5, 'two')\n",
            encoding="utf-8",
        )
        ns0 = _exec_script(script, with_edit_mode=True)
        sidecar = script.with_suffix(".tweaks.json")
        p0 = plan_rewrites(
            ns0["fig"]._tracked_artists,
            {"ax0_text_0": {"text": "changed"}, "ax0_text_1": {"text": "new"}},
            default_sidecar_path=sidecar,
            force_sidecar=True,
        )
        sidecar.write_text(p0.sidecar_updated, encoding="utf-8")

        # Prepend 'added' and execute with capture + apply_tweaks
        script.write_text(
            "import plotato as plt\n"
            "fig, ax = plt.subplots()\n"
            "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
            "ax.text(0.1, 0.1, 'added')\n"
            "ax.text(0.2, 0.2, 'one')\n"
            "ax.text(0.5, 0.5, 'two')\n",
            encoding="utf-8",
        )
        ns1 = _exec_script(script, with_edit_mode=True)
        fig1 = ns1["fig"]
        assert apply_tweaks(fig1, sidecar) == 2
        return (script, sidecar, fig1)

    # Case A: Save 'changed' as 'latest' to code -> rerun yields ['added', 'latest', 'new']
    script_a, sidecar_a, fig_a = _make_replayed_case("reconcile_code")
    sess_a = edit(fig_a, block=False, open_browser=False)
    auth_a = {"X-Plotato-Token": sess_a.token}
    try:
        st, _ = _http_req(
            f"{sess_a.base_url}/api/update",
            method="POST",
            headers=auth_a,
            payload={"artist_id": "ax0_text_1", "changes": {"text": "latest"}},
        )
        assert st == 200
        st, _ = _http_req(
            f"{sess_a.base_url}/api/save",
            method="POST",
            headers=auth_a,
            payload={"mode": "code"},
        )
        assert st == 200
    finally:
        sess_a.stop()

    ns_a_re = _exec_script(script_a, with_edit_mode=False)
    apply_tweaks(ns_a_re["fig"], sidecar_a)
    texts_a = [
        a["text"]
        for a in json.loads(ns_a_re["fig"].to_json())["axes"][0]["annotations"]
    ]
    assert texts_a == ["added", "latest", "new"]

    # Case B: Save x=0.7 to tweaks -> merges into 'one' without corrupting 'two' -> replay applies both!
    script_b, sidecar_b, fig_b = _make_replayed_case("reconcile_tweaks")
    sess_b = edit(fig_b, block=False, open_browser=False)
    auth_b = {"X-Plotato-Token": sess_b.token}
    try:
        st, _ = _http_req(
            f"{sess_b.base_url}/api/update",
            method="POST",
            headers=auth_b,
            payload={"artist_id": "ax0_text_1", "changes": {"x": 0.7}},
        )
        assert st == 200
        st, _ = _http_req(
            f"{sess_b.base_url}/api/save",
            method="POST",
            headers=auth_b,
            payload={"mode": "sidecar"},
        )
        assert st == 200
    finally:
        sess_b.stop()

    ns_b_re = _exec_script(script_b, with_edit_mode=False)
    applied_b = apply_tweaks(ns_b_re["fig"], sidecar_b)
    assert applied_b == 2
    assert getattr(ns_b_re["fig"], "_last_tweaks_skipped", []) == []
    anns_b = json.loads(ns_b_re["fig"].to_json())["axes"][0]["annotations"]
    assert [a["text"] for a in anns_b] == ["added", "changed", "new"]
    assert anns_b[1]["x"] == pytest.approx(0.7)


def test_r4_b3_arrowless_annotation_offset_anchor_and_duplicate_gid(
    tmp_path: Path,
) -> None:
    # (a) Arrowless xy=(0.5, 0.5) with (10, 20) pt offset, save (15, 25) pt offset
    script_off = tmp_path / "arrowless_offset.py"
    script_off.write_text(
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "ax.set_xlim(0.0, 1.0)\n"
        "ax.set_ylim(0.0, 1.0)\n"
        "ax.annotate('Off', xy=(0.5, 0.5), xytext=(10.0, 20.0), textcoords='offset points')\n",
        encoding="utf-8",
    )
    ns_off = _exec_script(script_off, with_edit_mode=True)
    sc_off = script_off.with_suffix(".tweaks.json")
    p_off = plan_rewrites(
        ns_off["fig"]._tracked_artists,
        {"ax0_annotate_0": {"xytext": [15.0, 25.0]}},
        default_sidecar_path=sc_off,
        force_sidecar=True,
    )
    sc_off.write_text(p_off.sidecar_updated, encoding="utf-8")

    # Unchanged replay applies cleanly
    fig_r1, ax_r1 = plt.subplots()
    ax_r1.plot([0.0, 1.0], [0.0, 1.0])
    ax_r1.set_xlim(0.0, 1.0)
    ax_r1.set_ylim(0.0, 1.0)
    ax_r1.annotate(
        "Off", xy=(0.5, 0.5), xytext=(10.0, 20.0), textcoords="offset points"
    )
    orig_pos = json.loads(fig_r1.to_json())["axes"][0]["annotations"][0]
    assert apply_tweaks(fig_r1, sc_off) == 1
    new_pos = json.loads(fig_r1.to_json())["axes"][0]["annotations"][0]
    assert new_pos["x"] > orig_pos["x"] and new_pos["y"] > orig_pos["y"]

    # Adding a plain same-label annotation directly at anchor (0.5, 0.5) must NOT steal the offset
    fig_r2, ax_r2 = plt.subplots()
    ax_r2.plot([0.0, 1.0], [0.0, 1.0])
    ax_r2.set_xlim(0.0, 1.0)
    ax_r2.set_ylim(0.0, 1.0)
    ax_r2.annotate("Off", xy=(0.5, 0.5))
    ax_r2.annotate(
        "Off", xy=(0.5, 0.5), xytext=(10.0, 20.0), textcoords="offset points"
    )
    assert apply_tweaks(fig_r2, sc_off) == 1
    anns_r2 = json.loads(fig_r2.to_json())["axes"][0]["annotations"]
    assert anns_r2[0]["x"] == pytest.approx(0.5) and anns_r2[0]["y"] == pytest.approx(
        0.5
    )
    assert anns_r2[1]["x"] == pytest.approx(new_pos["x"], abs=1e-4)

    # (b) Keeping explicit xytext=(0.4, 0.4) while changing xy=(0.1, 0.2) -> (0.8, 0.9) must NOT match
    script_xy = tmp_path / "arrowless_xy_change.py"
    script_xy.write_text(
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "ax.annotate('Pin', xy=(0.1, 0.2), xytext=(0.4, 0.4))\n",
        encoding="utf-8",
    )
    ns_xy = _exec_script(script_xy, with_edit_mode=True)
    sc_xy = script_xy.with_suffix(".tweaks.json")
    p_xy = plan_rewrites(
        ns_xy["fig"]._tracked_artists,
        {"ax0_annotate_0": {"text": "MovedPin"}},
        default_sidecar_path=sc_xy,
        force_sidecar=True,
    )
    sc_xy.write_text(p_xy.sidecar_updated, encoding="utf-8")

    for cap in (False, True):
        with edit_mode(cap):
            fig_xy, ax_xy = plt.subplots()
            ax_xy.plot([0.0, 1.0], [0.0, 1.0])
            ax_xy.annotate("Pin", xy=(0.8, 0.9), xytext=(0.4, 0.4))
        assert apply_tweaks(fig_xy, sc_xy) == 0
        assert (
            json.loads(fig_xy.to_json())["axes"][0]["annotations"][0]["text"] == "Pin"
        )

    # (c) Duplicate arrowless gid='tag' rejected as ambiguous in BOTH capture modes
    script_agid = tmp_path / "arrowless_dup_gid.py"
    script_agid.write_text(
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "ax.annotate('A', xy=(0.2, 0.2), gid='tag')\n",
        encoding="utf-8",
    )
    ns_ag = _exec_script(script_agid, with_edit_mode=True)
    sc_ag = script_agid.with_suffix(".tweaks.json")
    p_ag = plan_rewrites(
        ns_ag["fig"]._tracked_artists,
        {"tag": {"text": "Edited"}},
        default_sidecar_path=sc_ag,
        force_sidecar=True,
    )
    sc_ag.write_text(p_ag.sidecar_updated, encoding="utf-8")

    for cap in (False, True):
        with edit_mode(cap):
            fig_dg, ax_dg = plt.subplots()
            ax_dg.plot([0.0, 1.0], [0.0, 1.0])
            ax_dg.annotate("A", xy=(0.2, 0.2), gid="tag")
            ax_dg.annotate("B", xy=(0.8, 0.8), gid="tag")
        assert apply_tweaks(fig_dg, sc_ag) == 0
        anns_dg = json.loads(fig_dg.to_json())["axes"][0]["annotations"]
        assert [a["text"] for a in anns_dg] == ["A", "B"]
        assert any(
            s.get("artist_id") == "tag"
            for s in getattr(fig_dg, "_last_tweaks_skipped", [])
        )


def test_r4_m1_explicit_xreverse_false_preserved_on_text_edit_save_and_reset(
    tmp_path: Path,
) -> None:
    _, ax_ctrl = plt.subplots()
    ax_ctrl.format(xreverse=False)
    ax_ctrl.plot([10.0, 5.0, 1.0], [1.0, 2.0, 3.0])
    expected_xlim = ax_ctrl.get_xlim()
    assert expected_xlim[0] < expected_xlim[1]

    for action in ("save", "reset"):
        script = tmp_path / f"xreverse_false_{action}.py"
        script.write_text(
            "import plotato as plt\n"
            "fig, ax = plt.subplots()\n"
            "ax.format(xreverse=False)\n"
            "ax.text(5.0, 2.0, 'Label', fontsize=9.0)\n",
            encoding="utf-8",
        )
        ns = _exec_script(script, with_edit_mode=True)
        fig, ax = ns["fig"], ns["ax"]
        assert ax._user_invert_x is True and ax._invert_x is False

        sess = edit(fig, block=False, open_browser=False)
        auth = {"X-Plotato-Token": sess.token}
        try:
            st, _ = _http_req(
                f"{sess.base_url}/api/update",
                method="POST",
                headers=auth,
                payload={"artist_id": "ax0_text_0", "changes": {"fontsize": 14.0}},
            )
            assert st == 200
            if action == "save":
                st, _ = _http_req(
                    f"{sess.base_url}/api/save",
                    method="POST",
                    headers=auth,
                    payload={"mode": "code"},
                )
            else:
                st, _ = _http_req(
                    f"{sess.base_url}/api/reset",
                    method="POST",
                    headers=auth,
                    payload={},
                )
            assert st == 200
        finally:
            sess.stop()

        assert ax._user_invert_x is True
        ax.plot([10.0, 5.0, 1.0], [1.0, 2.0, 3.0])
        assert ax.get_xlim() == pytest.approx(expected_xlim)


# ---------------------------------------------------------------------------
# 9. Round 5 Regression Suite (2 Blockers & 1 Major)
# ---------------------------------------------------------------------------


def test_r5_b1_reused_sidecar_key_after_code_save_and_undo_both_orders(
    tmp_path: Path,
) -> None:
    for order in ("added_first", "latest_first"):
        script = tmp_path / f"reuse_key_{order}.py"
        sidecar = script.with_suffix(".tweaks.json")
        orig = (
            "import plotato as plt\n"
            "fig, ax = plt.subplots()\n"
            "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
            "ax.text(0.1, 0.2, 'one')\n"
            "ax.text(0.3, 0.4, 'two')\n"
        )
        script.write_text(orig, encoding="utf-8")
        ns0 = _exec_script(script, with_edit_mode=True)
        tracked0 = ns0["fig"]._tracked_artists
        p0 = plan_rewrites(
            tracked0,
            {"ax0_text_0": {"text": "changed"}, "ax0_text_1": {"text": "new"}},
            default_sidecar_path=sidecar,
            force_sidecar=True,
        )
        sidecar.write_text(p0.sidecar_updated, encoding="utf-8")

        # Prepend a new text before 'one' and replay with capture enabled
        inserted = (
            "import plotato as plt\n"
            "fig, ax = plt.subplots()\n"
            "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
            "ax.text(0.05, 0.05, 'added')\n"
            "ax.text(0.1, 0.2, 'one')\n"
            "ax.text(0.3, 0.4, 'two')\n"
        )
        script.write_text(inserted, encoding="utf-8")
        ns1 = _exec_script(script, with_edit_mode=True)
        assert apply_tweaks(ns1["fig"], sidecar) == 2

        sess = edit(ns1["fig"], block=False, open_browser=False)
        auth = {"X-Plotato-Token": sess.token}
        try:
            # Step 1: Save 'changed' -> 'latest' to code (deletes old ax0_text_0 sidecar entry)
            st, _ = _http_req(
                f"{sess.base_url}/api/update",
                method="POST",
                headers=auth,
                payload={"artist_id": "ax0_text_1", "changes": {"text": "latest"}},
            )
            assert st == 200
            st, _ = _http_req(
                f"{sess.base_url}/api/save",
                method="POST",
                headers=auth,
                payload={"mode": "code"},
            )
            assert st == 200

            # Step 2: Rename 'added' -> 'first' and move 'latest' to x=0.7, save both to tweaks
            updates = [
                ("ax0_text_0", {"text": "first"}),
                ("ax0_text_1", {"x": 0.7}),
            ]
            if order == "latest_first":
                updates.reverse()
            for aid, ch in updates:
                st, _ = _http_req(
                    f"{sess.base_url}/api/update",
                    method="POST",
                    headers=auth,
                    payload={"artist_id": aid, "changes": ch},
                )
                assert st == 200
            st, _ = _http_req(
                f"{sess.base_url}/api/save",
                method="POST",
                headers=auth,
                payload={"mode": "sidecar"},
            )
            assert st == 200

            # Live figure labels must be ['first', 'latest', 'new']
            live_anns = json.loads(ns1["fig"].to_json())["axes"][0]["annotations"]
            assert [a["text"] for a in live_anns] == ["first", "latest", "new"]
            assert live_anns[1]["x"] == pytest.approx(0.7)

            # Replay in both uncaptured and captured modes must produce exact same result
            for cap in (False, True):
                ns_r = _exec_script(script, with_edit_mode=cap)
                assert apply_tweaks(ns_r["fig"], sidecar) == 3
                assert getattr(ns_r["fig"], "_last_tweaks_skipped", []) == []
                anns_r = json.loads(ns_r["fig"].to_json())["axes"][0]["annotations"]
                assert [a["text"] for a in anns_r] == ["first", "latest", "new"]
                assert anns_r[1]["x"] == pytest.approx(0.7)

            # Undo Step 2 then Undo Step 1 must restore original sidecar bindings cleanly
            st, _ = _http_req(
                f"{sess.base_url}/api/undo", method="POST", headers=auth, payload={}
            )
            assert st == 200
            st, _ = _http_req(
                f"{sess.base_url}/api/undo", method="POST", headers=auth, payload={}
            )
            assert st == 200
            ns_u = _exec_script(script, with_edit_mode=False)
            assert apply_tweaks(ns_u["fig"], sidecar) == 2
            anns_u = json.loads(ns_u["fig"].to_json())["axes"][0]["annotations"]
            assert [a["text"] for a in anns_u] == ["added", "changed", "new"]
        finally:
            sess.stop()


def test_r5_b2_strict_artist_kind_matching_text_vs_arrowless_annotate(
    tmp_path: Path,
) -> None:
    # (a) Arrowless annotation tweak MUST NEVER apply to a plain ax.text at same (0.4, 0.4)
    sc_ann = tmp_path / "ann_kind.tweaks.json"
    with edit_mode(True):
        fig_a, ax_a = plt.subplots()
        ax_a.plot([0.0, 1.0], [0.0, 1.0])
        ax_a.annotate("same", xy=(0.1, 0.2), xytext=(0.4, 0.4))
    p_a = plan_rewrites(
        fig_a._tracked_artists,
        {"ax0_annotate_0": {"text": "edited_ann"}},
        default_sidecar_path=sc_ann,
        force_sidecar=True,
    )
    sc_ann.write_text(p_a.sidecar_updated, encoding="utf-8")

    for cap in (False, True):
        with edit_mode(cap):
            fig_r, ax_r = plt.subplots()
            ax_r.plot([0.0, 1.0], [0.0, 1.0])
            ax_r.annotate("same", xy=(0.8, 0.9), xytext=(0.4, 0.4))
            ax_r.text(0.4, 0.4, "same")
        assert apply_tweaks(fig_r, sc_ann) == 0
        anns_r = json.loads(fig_r.to_json())["axes"][0]["annotations"]
        assert [a["text"] for a in anns_r] == ["same", "same"]
        assert len(getattr(fig_r, "_last_tweaks_skipped", [])) == 1

    # (b) Reverse: plain ax.text tweak MUST NEVER apply to an arrowless ax.annotate at (0.4, 0.4)
    sc_txt = tmp_path / "txt_kind.tweaks.json"
    with edit_mode(True):
        fig_t, ax_t = plt.subplots()
        ax_t.plot([0.0, 1.0], [0.0, 1.0])
        ax_t.text(0.4, 0.4, "same")
    p_t = plan_rewrites(
        fig_t._tracked_artists,
        {"ax0_text_0": {"text": "edited_txt"}},
        default_sidecar_path=sc_txt,
        force_sidecar=True,
    )
    sc_txt.write_text(p_t.sidecar_updated, encoding="utf-8")

    for cap in (False, True):
        with edit_mode(cap):
            fig_rt, ax_rt = plt.subplots()
            ax_rt.plot([0.0, 1.0], [0.0, 1.0])
            ax_rt.annotate("same", xy=(0.1, 0.2), xytext=(0.4, 0.4))
        assert apply_tweaks(fig_rt, sc_txt) == 0
        anns_rt = json.loads(fig_rt.to_json())["axes"][0]["annotations"]
        assert [a["text"] for a in anns_rt] == ["same"]
        assert len(getattr(fig_rt, "_last_tweaks_skipped", [])) == 1

    # (c) Cross-kind custom gid substitution also rejected cleanly
    sc_gid = tmp_path / "gid_kind.tweaks.json"
    with edit_mode(True):
        fig_g, ax_g = plt.subplots()
        ax_g.plot([0.0, 1.0], [0.0, 1.0])
        ax_g.text(0.4, 0.4, "same", gid="tag")
    p_g = plan_rewrites(
        fig_g._tracked_artists,
        {"tag": {"text": "edited_gid"}},
        default_sidecar_path=sc_gid,
        force_sidecar=True,
    )
    sc_gid.write_text(p_g.sidecar_updated, encoding="utf-8")
    for cap in (False, True):
        with edit_mode(cap):
            fig_rg, ax_rg = plt.subplots()
            ax_rg.plot([0.0, 1.0], [0.0, 1.0])
            ax_rg.annotate("same", xy=(0.1, 0.2), xytext=(0.4, 0.4), gid="tag")
        assert apply_tweaks(fig_rg, sc_gid) == 0
        assert len(getattr(fig_rg, "_last_tweaks_skipped", [])) == 1


def test_r5_m1_single_pass_mixed_save_no_duplicate_sidecar_entry(
    tmp_path: Path,
) -> None:
    script = tmp_path / "mixed_single_pass.py"
    sidecar = script.with_suffix(".tweaks.json")
    orig = (
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "x = 0.1\n"
        "ax.text(x, 0.1, 'a')\n"
    )
    script.write_text(orig, encoding="utf-8")
    ns = _exec_script(script, with_edit_mode=True)
    sess = edit(ns["fig"], block=False, open_browser=False)
    auth = {"X-Plotato-Token": sess.token}
    try:
        # Step 1: Save x=0.6 to tweaks
        st, _ = _http_req(
            f"{sess.base_url}/api/update",
            method="POST",
            headers=auth,
            payload={"artist_id": "ax0_text_0", "changes": {"x": 0.6}},
        )
        assert st == 200
        st, _ = _http_req(
            f"{sess.base_url}/api/save",
            method="POST",
            headers=auth,
            payload={"mode": "code"},
        )
        assert st == 200
        sc1 = json.loads(sidecar.read_text(encoding="utf-8"))
        assert len(sc1["tweaks"]) == 1

        # Step 2: In same session, save x=0.8 (tweaks) + text='edited' (code)
        st, _ = _http_req(
            f"{sess.base_url}/api/update",
            method="POST",
            headers=auth,
            payload={
                "artist_id": "ax0_text_0",
                "changes": {"x": 0.8, "text": "edited"},
            },
        )
        assert st == 200
        st, _ = _http_req(
            f"{sess.base_url}/api/save",
            method="POST",
            headers=auth,
            payload={"mode": "code"},
        )
        assert st == 200

        # Sidecar MUST contain exactly ONE entry (no duplicate key)
        sc2 = json.loads(sidecar.read_text(encoding="utf-8"))
        assert len(sc2["tweaks"]) == 1
        only_ent = next(iter(sc2["tweaks"].values()))
        assert only_ent["changes"] == {"x": 0.8}
        assert only_ent["match"]["text"] == "edited"

        # Replay in both captured and uncaptured modes applies x=0.8 cleanly
        for cap in (False, True):
            ns_r = _exec_script(script, with_edit_mode=cap)
            assert apply_tweaks(ns_r["fig"], sidecar) == 1
            assert getattr(ns_r["fig"], "_last_tweaks_skipped", []) == []
            ann = json.loads(ns_r["fig"].to_json())["axes"][0]["annotations"][0]
            assert ann["text"] == "edited"
            assert ann["x"] == pytest.approx(0.8)
    finally:
        sess.stop()


# ---------------------------------------------------------------------------
# 10. Round 6 Regression Suite (2 Final Replay Blockers)
# ---------------------------------------------------------------------------


def test_r6_b1_deleted_custom_gid_never_falls_through_to_sibling(
    tmp_path: Path,
) -> None:
    # Test plain text, arrowless annotation, and arrow annotation
    cases = [
        (
            "text",
            "ax.text(0.4, 0.4, 'same', color='red', gid='original')\n",
            "ax.text(0.4, 0.4, 'same', color='blue', gid='keep')\n",
            False,
        ),
        (
            "annotate_arrowless",
            "ax.annotate('same', xy=(0.1, 0.2), xytext=(0.4, 0.4), color='red', gid='original')\n",
            "ax.annotate('same', xy=(0.1, 0.2), xytext=(0.4, 0.4), color='blue', gid='keep')\n",
            False,
        ),
        (
            "annotate_arrow",
            "ax.annotate('same', xy=(0.1, 0.2), xytext=(0.4, 0.4), color='red', arrowprops={'arrowstyle': '->'}, gid='original')\n",
            "ax.annotate('same', xy=(0.1, 0.2), xytext=(0.4, 0.4), color='blue', arrowprops={'arrowstyle': '->'}, gid='keep')\n",
            True,
        ),
    ]
    for label, line_orig, line_keep, is_arrow in cases:
        script = tmp_path / f"del_gid_{label}.py"
        sidecar = script.with_suffix(".tweaks.json")
        header = (
            "import plotato as plt\n"
            "fig, ax = plt.subplots()\n"
            "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        )
        script.write_text(header + line_orig + line_keep, encoding="utf-8")
        ns0 = _exec_script(script, with_edit_mode=True)
        sess = edit(ns0["fig"], block=False, open_browser=False)
        auth = {"X-Plotato-Token": sess.token}
        try:
            st, _ = _http_req(
                f"{sess.base_url}/api/update",
                method="POST",
                headers=auth,
                payload={"artist_id": "original", "changes": {"text": "renamed"}},
            )
            assert st == 200
            st, _ = _http_req(
                f"{sess.base_url}/api/save",
                method="POST",
                headers=auth,
                payload={"mode": "sidecar"},
            )
            assert st == 200
        finally:
            sess.stop()

        # Unchanged replay applies cleanly to 'original' and leaves 'keep' untouched
        for cap in (False, True):
            ns_ok = _exec_script(script, with_edit_mode=cap)
            assert apply_tweaks(ns_ok["fig"], sidecar) == 1
            assert getattr(ns_ok["fig"], "_last_tweaks_skipped", []) == []
            ax_doc = json.loads(ns_ok["fig"].to_json())["axes"][0]
            if is_arrow:
                txts = [p["Arrow"]["text"] for p in ax_doc["patches"] if "Arrow" in p]
            else:
                txts = [a["text"] for a in ax_doc["annotations"]]
            assert txts == ["renamed", "same"]

        # Delete 'original' -> replay MUST skip (0 applied, 1 skipped) and keep 'keep' as 'same'
        script.write_text(header + line_keep, encoding="utf-8")
        for cap in (False, True):
            ns_del = _exec_script(script, with_edit_mode=cap)
            assert apply_tweaks(ns_del["fig"], sidecar) == 0
            skipped = getattr(ns_del["fig"], "_last_tweaks_skipped", [])
            assert len(skipped) == 1
            assert skipped[0]["artist_id"] == "original"
            ax_doc = json.loads(ns_del["fig"].to_json())["axes"][0]
            if is_arrow:
                txts = [p["Arrow"]["text"] for p in ax_doc["patches"] if "Arrow" in p]
            else:
                txts = [a["text"] for a in ax_doc["annotations"]]
            assert txts == ["same"]

    # Inverse: deleting an un-ID'd text MUST NOT hijack a gid='keep' sibling at shared coords
    script_inv = tmp_path / "del_unid_keep_gid.py"
    sc_inv = script_inv.with_suffix(".tweaks.json")
    hdr = (
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
    )
    script_inv.write_text(
        hdr + "ax.text(0.4, 0.4, 'same')\n" + "ax.text(0.4, 0.4, 'same', gid='keep')\n",
        encoding="utf-8",
    )
    ns_i0 = _exec_script(script_inv, with_edit_mode=True)
    p_i = plan_rewrites(
        ns_i0["fig"]._tracked_artists,
        {"ax0_text_0": {"text": "renamed_unid"}},
        default_sidecar_path=sc_inv,
        force_sidecar=True,
    )
    sc_inv.write_text(p_i.sidecar_updated, encoding="utf-8")
    script_inv.write_text(
        hdr + "ax.text(0.4, 0.4, 'same', gid='keep')\n", encoding="utf-8"
    )
    for cap in (False, True):
        ns_ir = _exec_script(script_inv, with_edit_mode=cap)
        assert apply_tweaks(ns_ir["fig"], sc_inv) == 0
        assert len(getattr(ns_ir["fig"], "_last_tweaks_skipped", [])) == 1
        anns = json.loads(ns_ir["fig"].to_json())["axes"][0]["annotations"]
        assert [a["text"] for a in anns] == ["same"]


def test_r6_b2_plain_text_coord_space_and_container_matching(
    tmp_path: Path,
) -> None:
    script = tmp_path / "coord_space_text.py"
    sidecar = script.with_suffix(".tweaks.json")
    orig = (
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 100.0], [0.0, 100.0])\n"
        "ax.set_xlim(0.0, 100.0)\n"
        "ax.set_ylim(0.0, 100.0)\n"
        "ax.text(0.4, 0.4, 'same', transform=ax.transAxes)\n"
        "ax.text(0.4, 0.4, 'same')\n"
    )
    script.write_text(orig, encoding="utf-8")
    ns0 = _exec_script(script, with_edit_mode=True)
    sess = edit(ns0["fig"], block=False, open_browser=False)
    auth = {"X-Plotato-Token": sess.token}
    try:
        st, _ = _http_req(
            f"{sess.base_url}/api/update",
            method="POST",
            headers=auth,
            payload={"artist_id": "ax0_text_0", "changes": {"text": "axes_edited"}},
        )
        assert st == 200
        st, _ = _http_req(
            f"{sess.base_url}/api/save",
            method="POST",
            headers=auth,
            payload={"mode": "sidecar"},
        )
        assert st == 200
    finally:
        sess.stop()

    # (a) Unchanged replay applies unambiguously to transAxes label only (NOT skipped as ambiguous!)
    for cap in (False, True):
        ns_ok = _exec_script(script, with_edit_mode=cap)
        assert apply_tweaks(ns_ok["fig"], sidecar) == 1
        assert getattr(ns_ok["fig"], "_last_tweaks_skipped", []) == []
        anns = json.loads(ns_ok["fig"].to_json())["axes"][0]["annotations"]
        assert [(a["text"], bool(a.get("in_axes_fraction"))) for a in anns] == [
            ("axes_edited", True),
            ("same", False),
        ]

    # (b) Moving transAxes label to (0.6, 0.6) skips cleanly without mutating data label at (0.4, 0.4)
    moved = orig.replace(
        "ax.text(0.4, 0.4, 'same', transform=ax.transAxes)",
        "ax.text(0.6, 0.6, 'same', transform=ax.transAxes)",
    )
    script.write_text(moved, encoding="utf-8")
    for cap in (False, True):
        ns_mv = _exec_script(script, with_edit_mode=cap)
        assert apply_tweaks(ns_mv["fig"], sidecar) == 0
        assert len(getattr(ns_mv["fig"], "_last_tweaks_skipped", [])) == 1
        anns = json.loads(ns_mv["fig"].to_json())["axes"][0]["annotations"]
        assert [a["text"] for a in anns] == ["same", "same"]

    # (c) Figure-container text vs axes-container transAxes text at identical (0.4, 0.4)
    sc_fig = tmp_path / "fig_vs_axes.tweaks.json"
    with edit_mode(True):
        fig_c, ax_c = plt.subplots()
        ax_c.plot([0.0, 1.0], [0.0, 1.0])
        ax_c.text(0.4, 0.4, "same", transform=fig_c.transFigure)
        ax_c.text(0.4, 0.4, "same", transform=ax_c.transAxes)
    fig_aid = next(
        aid
        for aid, r in fig_c._tracked_artists.items()
        if r.kind == "text" and r.binding.get("is_figure_ann")
    )
    p_c = plan_rewrites(
        fig_c._tracked_artists,
        {fig_aid: {"text": "fig_only"}},
        default_sidecar_path=sc_fig,
        force_sidecar=True,
    )
    sc_fig.write_text(p_c.sidecar_updated, encoding="utf-8")
    for cap in (False, True):
        with edit_mode(cap):
            fig_cr, ax_cr = plt.subplots()
            ax_cr.plot([0.0, 1.0], [0.0, 1.0])
            ax_cr.text(0.4, 0.4, "same", transform=fig_cr.transFigure)
            ax_cr.text(0.4, 0.4, "same", transform=ax_cr.transAxes)
        assert apply_tweaks(fig_cr, sc_fig) == 1
        doc_cr = json.loads(fig_cr.to_json())
        assert [a["text"] for a in doc_cr["annotations"]] == ["fig_only"]
        assert [a["text"] for a in doc_cr["axes"][0]["annotations"]] == ["same"]


# ---------------------------------------------------------------------------
# 11. Round 7 Regression Suite (O(1) Arrow Metadata & Interleaved Patches)
# ---------------------------------------------------------------------------


def test_r7_arrow_annotate_zero_spec_meta_reads_and_linear_scaling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PLOTATO_EDIT", raising=False)
    fig, ax = plt.subplots()
    ax.plot([0.0, 1.0], [0.0, 1.0])

    counts = {"spec_meta_json": 0, "to_json": 0}
    real_handle = ax._handle

    class _CountingHandle:
        def __getattr__(self, name: str) -> Any:
            if name in counts:

                def _counted(*args: Any, **kwargs: Any) -> Any:
                    counts[name] += 1
                    return getattr(real_handle, name)(*args, **kwargs)

                return _counted
            return getattr(real_handle, name)

    counting = _CountingHandle()
    ax._handle = counting
    fig._handle = counting
    try:
        t0 = time.thread_time()
        for _ in range(300):
            ax.annotate("same", xy=(0.1, 0.2), xytext=(0.4, 0.4), arrowprops={})
        elapsed_ms = (time.thread_time() - t0) * 1000.0
    finally:
        ax._handle = real_handle
        fig._handle = real_handle

    assert counts["spec_meta_json"] == 0
    assert counts["to_json"] == 0
    assert elapsed_ms < 250.0


def test_r7_interleaved_patches_arrow_replay_and_deleted_gid(
    tmp_path: Path,
) -> None:
    script = tmp_path / "interleaved_arrows.py"
    sidecar = script.with_suffix(".tweaks.json")
    header = (
        "import plotato as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
        "ax.add_patch(plt.Rectangle((0.02, 0.02), 0.1, 0.1, facecolor='#e2e8f0'))\n"
    )
    line_orig = "ax.annotate('same', xy=(0.1, 0.2), xytext=(0.4, 0.4), arrowprops={}, gid='original')\n"
    mid_patches = (
        "ax.add_patch(plt.Circle((0.8, 0.8), 0.05, facecolor='#bfdbfe'))\n"
        "ax.add_patch(plt.FancyBboxPatch((0.6, 0.1), 0.1, 0.1, facecolor='#fde68a'))\n"
        "ax.arrow(0.1, 0.85, 0.12, 0.0)\n"
    )
    line_keep = "ax.annotate('same', xy=(0.1, 0.2), xytext=(0.4, 0.4), arrowprops={}, gid='keep')\n"
    line_untagged = (
        "ax.annotate('plain_arr', xy=(0.5, 0.5), xytext=(0.7, 0.7), arrowprops={})\n"
    )
    tail_patch = (
        "ax.add_patch(plt.Rectangle((0.85, 0.02), 0.1, 0.1, facecolor='#fecaca'))\n"
    )

    full_src = header + line_orig + mid_patches + line_keep + line_untagged + tail_patch
    script.write_text(full_src, encoding="utf-8")

    ns0 = _exec_script(script, with_edit_mode=True)
    untagged_aid = next(
        aid
        for aid, rec in ns0["fig"]._tracked_artists.items()
        if rec.kind == "annotate" and rec.props.get("text") == "plain_arr"
    )
    sess = edit(ns0["fig"], block=False, open_browser=False)
    auth = {"X-Plotato-Token": sess.token}
    try:
        for aid, new_txt in (
            ("original", "orig_edited"),
            (untagged_aid, "plain_edited"),
        ):
            st, _ = _http_req(
                f"{sess.base_url}/api/update",
                method="POST",
                headers=auth,
                payload={"artist_id": aid, "changes": {"text": new_txt}},
            )
            assert st == 200
        st, _ = _http_req(
            f"{sess.base_url}/api/save",
            method="POST",
            headers=auth,
            payload={"mode": "sidecar"},
        )
        assert st == 200
    finally:
        sess.stop()

    # Unchanged replay (both captured & uncaptured) with all interleaved patches
    for cap in (False, True):
        ns_ok = _exec_script(script, with_edit_mode=cap)
        assert apply_tweaks(ns_ok["fig"], sidecar) == 2
        assert getattr(ns_ok["fig"], "_last_tweaks_skipped", []) == []
        patches = json.loads(ns_ok["fig"].to_json())["axes"][0]["patches"]
        arr_texts = [p["Arrow"].get("text") for p in patches if "Arrow" in p]
        assert arr_texts == ["orig_edited", None, "same", "plain_edited"]

    # Delete 'original' and prepend an extra Rectangle -> 'original' skips cleanly, 'keep' untouched, untagged still updates
    deleted_src = (
        header
        + "ax.add_patch(plt.Rectangle((0.05, 0.5), 0.08, 0.08, facecolor='#bbf7d0'))\n"
        + mid_patches
        + line_keep
        + line_untagged
        + tail_patch
    )
    script.write_text(deleted_src, encoding="utf-8")
    for cap in (False, True):
        ns_del = _exec_script(script, with_edit_mode=cap)
        assert apply_tweaks(ns_del["fig"], sidecar) == 1
        skipped = getattr(ns_del["fig"], "_last_tweaks_skipped", [])
        assert len(skipped) == 1
        assert skipped[0]["artist_id"] == "original"
        patches = json.loads(ns_del["fig"].to_json())["axes"][0]["patches"]
        arr_texts = [p["Arrow"].get("text") for p in patches if "Arrow" in p]
        assert arr_texts == [None, "same", "plain_edited"]


# ---------------------------------------------------------------------------
# 12. Round 8 Regression Suite (Purge Cleared Tracking on cla() & fig.clear())
# ---------------------------------------------------------------------------


def test_r8_clear_purges_tracked_arrows_texts_and_arrowless_annotations(
    tmp_path: Path,
) -> None:
    artist_cases = [
        (
            "arrow",
            "ax.annotate('gone', xy=(0.1, 0.2), xytext=(0.4, 0.4), arrowprops={}, gid='original')\n",
            "ax.annotate('same', xy=(0.1, 0.2), xytext=(0.4, 0.4), arrowprops={}, gid='keep')\n",
            True,
        ),
        (
            "text",
            "ax.text(0.4, 0.4, 'gone', gid='original')\n",
            "ax.text(0.4, 0.4, 'same', gid='keep')\n",
            False,
        ),
        (
            "arrowless",
            "ax.annotate('gone', xy=(0.1, 0.2), xytext=(0.4, 0.4), gid='original')\n",
            "ax.annotate('same', xy=(0.1, 0.2), xytext=(0.4, 0.4), gid='keep')\n",
            False,
        ),
    ]
    for kind_lbl, pre_line, post_line, is_arrow in artist_cases:
        for clear_mode in ("cla", "fig_clear"):
            script = tmp_path / f"clear_{kind_lbl}_{clear_mode}.py"
            sidecar = script.with_suffix(".tweaks.json")
            clear_stmt = "ax.cla()\n" if clear_mode == "cla" else "fig.clear()\n"
            src = (
                "import plotato as plt\n"
                "fig, ax = plt.subplots()\n"
                "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
                "ax.add_patch(plt.Rectangle((0.02, 0.02), 0.1, 0.1, facecolor='#e2e8f0'))\n"
                + pre_line
                + clear_stmt
                + "ax.plot([0.0, 1.0], [0.0, 1.0])\n"
                + "ax.add_patch(plt.Circle((0.8, 0.8), 0.05, facecolor='#bfdbfe'))\n"
                + post_line
            )
            script.write_text(src, encoding="utf-8")

            ns = _exec_script(script, with_edit_mode=True)
            tracked = ns["fig"]._tracked_artists
            assert "original" not in tracked
            assert "keep" in tracked

            sess = edit(ns["fig"], block=False, open_browser=False)
            auth = {"X-Plotato-Token": sess.token}
            try:
                st, state_doc = _http_req(f"{sess.base_url}/api/state", headers=auth)
                assert st == 200
                ids = [a["artist_id"] for a in state_doc["artists"]]
                assert "original" not in ids
                assert "keep" in ids

                # Updating cleared 'original' MUST be rejected cleanly
                st_bad, _ = _http_req(
                    f"{sess.base_url}/api/update",
                    method="POST",
                    headers=auth,
                    payload={"artist_id": "original", "changes": {"text": "bad"}},
                )
                assert st_bad == 400

                # Save sidecar rename for 'keep', then verify replay updates BOTH native & tracked state
                st, _ = _http_req(
                    f"{sess.base_url}/api/update",
                    method="POST",
                    headers=auth,
                    payload={"artist_id": "keep", "changes": {"text": "edited"}},
                )
                assert st == 200
                st, _ = _http_req(
                    f"{sess.base_url}/api/save",
                    method="POST",
                    headers=auth,
                    payload={"mode": "sidecar"},
                )
                assert st == 200
            finally:
                sess.stop()

            # Replay sidecar under edit_mode(True): native & captured state MUST match, no 'original'
            ns_sc = _exec_script(script, with_edit_mode=True)
            assert apply_tweaks(ns_sc["fig"], sidecar) == 1
            assert getattr(ns_sc["fig"], "_last_tweaks_skipped", []) == []
            assert "original" not in ns_sc["fig"]._tracked_artists
            assert ns_sc["fig"]._tracked_artists["keep"].props["text"] == "edited"
            ax_doc = json.loads(ns_sc["fig"].to_json())["axes"][0]
            if is_arrow:
                txts = [p["Arrow"]["text"] for p in ax_doc["patches"] if "Arrow" in p]
            else:
                txts = [a["text"] for a in ax_doc["annotations"]]
            assert txts == ["edited"]

            # Save to code MUST rewrite ONLY the post-clear call ('keep'), leaving pre-clear 'gone' untouched
            sidecar.unlink()
            ns_code = _exec_script(script, with_edit_mode=True)
            sess_c = edit(ns_code["fig"], block=False, open_browser=False)
            auth_c = {"X-Plotato-Token": sess_c.token}
            try:
                st, _ = _http_req(
                    f"{sess_c.base_url}/api/update",
                    method="POST",
                    headers=auth_c,
                    payload={"artist_id": "keep", "changes": {"text": "saved_post"}},
                )
                assert st == 200
                st, _ = _http_req(
                    f"{sess_c.base_url}/api/save",
                    method="POST",
                    headers=auth_c,
                    payload={"mode": "code"},
                )
                assert st == 200
            finally:
                sess_c.stop()

            rewritten = script.read_text(encoding="utf-8")
            assert "'gone'" in rewritten
            assert "'saved_post'" in rewritten
            ns_re = _exec_script(script, with_edit_mode=False)
            ax_re = json.loads(ns_re["fig"].to_json())["axes"][0]
            if is_arrow:
                txts_re = [p["Arrow"]["text"] for p in ax_re["patches"] if "Arrow" in p]
            else:
                txts_re = [a["text"] for a in ax_re["annotations"]]
            assert txts_re == ["saved_post"]

    # Also verify cla() on axes 0 preserves tracked artists on axes 1
    with edit_mode(True):
        fig2, (ax0, ax1) = plt.subplots(1, 2)
        ax0.text(0.2, 0.2, "zero", gid="g0")
        ax1.text(0.2, 0.2, "one", gid="g1")
        ax0.cla()
        ax0.text(0.5, 0.5, "zero_new", gid="g0_new")
    t2 = fig2._tracked_artists
    assert "g0" not in t2
    assert "g0_new" in t2
    assert "g1" in t2


# ---------------------------------------------------------------------------
# 13. Round 9 Regression Suite (Preserve Callsite Ownership History Across Clears)
# ---------------------------------------------------------------------------


def test_r9_shared_helper_ownership_preserved_across_clear_all_orders_modes_and_kinds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper_cases = [
        (
            "format_title",
            "    ax.format(title='same')\n",
            "label = ax1.get_title()\n",
            "ax0_title",
        ),
        (
            "text",
            "    ax.text(0.2, 0.2, 'same')\n",
            "label = ax1.texts[0].get_text()\n",
            "ax0_text_0",
        ),
        (
            "arrowless",
            "    ax.annotate('same', xy=(0.1, 0.2), xytext=(0.4, 0.4))\n",
            "label = json.loads(fig1.to_json())['axes'][0]['annotations'][0]['text']\n",
            "ax0_annotate_0",
        ),
        (
            "arrow",
            "    ax.annotate('same', xy=(0.1, 0.2), xytext=(0.4, 0.4), arrowprops={})\n",
            "label = json.loads(fig1.to_json())['axes'][0]['patches'][0]['Arrow']['text']\n",
            "ax0_annotate_0",
        ),
    ]

    for kind_lbl, helper_body, derive_line, target_aid in helper_cases:
        for clear_stmt in ("ax1.cla()\n", "fig1.clear()\n"):
            for order in ("fig2_before_clear", "fig2_after_clear"):
                for use_env in (False, True):
                    tag = f"{kind_lbl}_{clear_stmt[:3]}_{order}_{'env' if use_env else 'ctx'}"
                    script = tmp_path / f"r9_{tag}.py"
                    sidecar = script.with_suffix(".tweaks.json")
                    if order == "fig2_before_clear":
                        body = (
                            "style(ax1)\n"
                            "style(ax2)\n"
                            + derive_line
                            + clear_stmt
                            + "ax1.text(0.3, 0.4, label, gid='derived')\n"
                        )
                    else:
                        body = (
                            "style(ax1)\n"
                            + derive_line
                            + clear_stmt
                            + "ax1.text(0.3, 0.4, label, gid='derived')\n"
                            + "style(ax2)\n"
                        )
                    orig = (
                        "import json\n"
                        "import plotato as plt\n"
                        "def style(ax):\n"
                        + helper_body
                        + "fig1, ax1 = plt.subplots()\n"
                        "fig2, ax2 = plt.subplots()\n" + body
                    )
                    script.write_text(orig, encoding="utf-8")

                    if use_env:
                        monkeypatch.setenv("PLOTATO_EDIT", "1")
                        ns = _exec_script(script, with_edit_mode=False)
                        monkeypatch.delenv("PLOTATO_EDIT", raising=False)
                    else:
                        ns = _exec_script(script, with_edit_mode=True)

                    sess = edit(ns["fig2"], block=False, open_browser=False)
                    auth = {"X-Plotato-Token": sess.token}
                    try:
                        st, _ = _http_req(
                            f"{sess.base_url}/api/update",
                            method="POST",
                            headers=auth,
                            payload={
                                "artist_id": target_aid,
                                "changes": {"text": "edited"},
                            },
                        )
                        assert st == 200
                        st, _ = _http_req(
                            f"{sess.base_url}/api/save",
                            method="POST",
                            headers=auth,
                            payload={"mode": "code"},
                        )
                        assert st == 200
                    finally:
                        sess.stop()

                    # Source MUST stay untouched and fig2 edit MUST route to sidecar
                    assert script.read_text(encoding="utf-8") == orig
                    assert sidecar.is_file()

                    # Rerun: fig1 derived visible output stays 'same', fig2 sidecar applies 'edited'
                    ns_re = _exec_script(script, with_edit_mode=False)
                    fig1_anns = json.loads(ns_re["fig1"].to_json())["axes"][0][
                        "annotations"
                    ]
                    assert [a["text"] for a in fig1_anns] == ["same"]
                    assert apply_tweaks(ns_re["fig2"], sidecar) == 1
                    assert getattr(ns_re["fig2"], "_last_tweaks_skipped", []) == []

    # Also verify same-figure clear-and-re-call protects derived pre-clear label
    script_same = tmp_path / "r9_same_fig_clear_recall.py"
    sc_same = script_same.with_suffix(".tweaks.json")
    orig_same = (
        "import plotato as plt\n"
        "def style(ax):\n"
        "    ax.format(title='same')\n"
        "fig1, ax1 = plt.subplots()\n"
        "style(ax1)\n"
        "label = ax1.get_title()\n"
        "ax1.cla()\n"
        "ax1.text(0.3, 0.4, label, gid='derived')\n"
        "style(ax1)\n"
    )
    script_same.write_text(orig_same, encoding="utf-8")
    ns_s = _exec_script(script_same, with_edit_mode=True)
    sess_s = edit(ns_s["fig1"], block=False, open_browser=False)
    auth_s = {"X-Plotato-Token": sess_s.token}
    try:
        st, _ = _http_req(
            f"{sess_s.base_url}/api/update",
            method="POST",
            headers=auth_s,
            payload={"artist_id": "ax0_title", "changes": {"text": "edited"}},
        )
        assert st == 200
        st, _ = _http_req(
            f"{sess_s.base_url}/api/save",
            method="POST",
            headers=auth_s,
            payload={"mode": "code"},
        )
        assert st == 200
    finally:
        sess_s.stop()
    assert script_same.read_text(encoding="utf-8") == orig_same
    assert sc_same.is_file()
