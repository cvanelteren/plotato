"""Tests for ``plotato.codemode`` (schema, exec, inspect, security, and MCP stdio)."""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import plotato as plt
import pytest
from plotato.codemode import (
    MCP_TOOLS,
    CodeModeServer,
    plotato_exec,
    plotato_inspect,
    plotato_schema,
    serve_mcp,
)

# ---------------------------------------------------------------------------
# 1. Lazy submodule export & plotato_schema
# ---------------------------------------------------------------------------


def test_codemode_lazy_export() -> None:
    assert hasattr(plt, "codemode")
    assert plt.codemode.plotato_schema is plotato_schema
    assert plt.codemode.plotato_exec is plotato_exec
    assert plt.codemode.plotato_inspect is plotato_inspect


def test_schema_overview_topics_and_consistent_counts() -> None:
    overview = plotato_schema()
    assert overview["package"] == "plotato"
    assert overview["version"] == plt.version()
    topic_names = {t["topic"] for t in overview["topics"]}
    for required in (
        "figure",
        "axes",
        "1d",
        "2d",
        "stats",
        "geo",
        "bio",
        "chem",
        "sci_proj",
        "rc",
        "spec",
    ):
        assert required in topic_names
    assert "quickstart" in overview

    # Every catalog topic count must match total_symbols == returned at limit=100
    for topic_entry in overview["topics"]:
        if "count" not in topic_entry:
            continue
        res = plotato_schema(topic=topic_entry["topic"], limit=100)
        assert res["topic"] == topic_entry["topic"]
        assert res["returned"] == res["total_symbols"] == topic_entry["count"]
        assert all("symbol" in s and "signature" in s for s in res["symbols"])

    rc_info = plotato_schema(topic="rc")
    assert rc_info["total_keys"] > 50
    assert "text.mode" in rc_info["common_keys"]

    spec_info = plotato_schema(topic="spec")
    assert spec_info["kind"] == "field_inventory"
    assert "axes" in spec_info["top_level_keys"]
    assert isinstance(spec_info["minimal_example"], dict)
    fig = plt.Figure.from_json(json.dumps(spec_info["minimal_example"]))
    assert len(fig.axes) == 1


def test_schema_exact_symbol_explicit_owners_search_and_validation() -> None:
    sym = plotato_schema(topic="Axes.pcolormesh", detail="full")
    assert sym["found"] is True
    assert sym["symbol"]["symbol"] == "Axes.pcolormesh"
    assert "parameters" in sym["symbol"] and len(sym["symbol"]["parameters"]) > 0

    # Explicit plt./plotato. prefixes must preserve the top-level module owner
    for name in ("subplots", "figure", "to_rgba"):
        res = plotato_schema(f"plt.{name}")
        assert res["found"] is True
        assert res["symbol"]["symbol"] == f"plt.{name}"
        res2 = plotato_schema(f"plotato.{name}")
        assert res2["found"] is True
        assert res2["symbol"]["symbol"] == f"plt.{name}"

    # Bare "subplots" prioritizes the top-level constructor
    assert plotato_schema("subplots")["symbol"]["symbol"] == "plt.subplots"
    # plt.plot does not exist on top-level plotato module
    assert plotato_schema("plt.plot")["found"] is False

    search = plotato_schema(query="violin", limit=8)
    assert search["returned"] >= 1
    assert any("violin" in m["symbol"].lower() for m in search["matches"])

    unknown = plotato_schema(topic="nonexistent_plot_xyz")
    assert unknown["found"] is False
    assert "available_topics" in unknown

    bad_detail: Any = "verbose"
    bad_limit: Any = True
    bad_topic: Any = True
    bad_query: Any = 1
    with pytest.raises(ValueError):
        plotato_schema(detail=bad_detail)
    with pytest.raises(ValueError):
        plotato_schema(limit=0)
    with pytest.raises(ValueError):
        plotato_schema(limit=bad_limit)
    with pytest.raises(TypeError):
        plotato_schema(topic=bad_topic)
    with pytest.raises(TypeError):
        plotato_schema(query=bad_query)


def test_schema_search_succeeds_without_optional_pillow(tmp_path: Path) -> None:
    package_parent = Path(plt.__file__).resolve().parents[1]
    numpy_path = Path(np.__file__).resolve().parent
    for name in ("numpy", "numpy.libs", "numpy.dylibs"):
        source = numpy_path.parent / name
        if source.is_dir():
            (tmp_path / name).symlink_to(source, target_is_directory=True)
    env = dict(
        os.environ, PYTHONPATH=os.pathsep.join([str(package_parent), str(tmp_path)])
    )
    src = (
        "from plotato.codemode import plotato_schema\n"
        "assert plotato_schema(query='violin')['returned'] > 0\n"
        "assert plotato_schema(topic='unlisted_example_xyz')['found'] is False\n"
        "anim = plotato_schema(topic='animation')\n"
        "assert anim['topic'] == 'animation'\n"
    )
    result = subprocess.run(
        [sys.executable, "-S", "-c", src],
        check=False,
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr[-500:]


# ---------------------------------------------------------------------------
# 2. plotato_exec (Python code mode + declarative FigureSpec fast path)
# ---------------------------------------------------------------------------


def test_exec_python_png_svg_pdf_html_typst_json(tmp_path: Path) -> None:
    snippet = """
x = np.linspace(0, 2 * np.pi, 50)
y = np.sin(x)
print("points:", len(x))
fig, ax = plt.subplots(figsize=(4.5, 3.0))
ax.plot(x, y, label="sin")
ax.format(xlabel="Phase ($x$)", ylabel="Signal ($y$)", title="Wave")
ax.legend()
"""
    png_path = tmp_path / "wave.png"
    res = plotato_exec(
        code=snippet,
        output_format="png",
        dpi=100,
        output_path=png_path,
        include_spec=True,
        include_inspect=True,
    )
    assert res["ok"] is True
    assert res["output_format"] == "png"
    assert res["mime_type"] == "image/png"
    assert res["width_px"] > 100 and res["height_px"] > 100
    assert "points: 50" in res["stdout"]
    raw_png = base64.b64decode(res["data_base64"])
    assert raw_png.startswith(b"\x89PNG\r\n\x1a\n")
    assert png_path.read_bytes() == raw_png
    assert res["inspect"]["status"] == "ok"
    assert res["inspect"]["figure"]["render_dpi"] == 100.0

    spec_json = res["spec_json"]
    svg_res = plotato_exec(spec=spec_json, output_format="svg")
    assert svg_res["ok"] is True
    assert "<svg" in svg_res["text"] and "</svg>" in svg_res["text"]

    pdf_res = plotato_exec(spec=json.loads(spec_json), output_format="pdf")
    assert base64.b64decode(pdf_res["data_base64"]).startswith(b"%PDF-")

    html_res = plotato_exec(spec=spec_json, output_format="html")
    assert "<svg" in html_res["text"] or "<div" in html_res["text"]

    typst_res = plotato_exec(spec=spec_json, output_format="typst")
    assert "#set page(" in typst_res["text"]

    json_res = plotato_exec(spec=spec_json, output_format="json", include_inspect=False)
    assert "inspect" not in json_res
    assert isinstance(json.loads(json_res["text"]), dict)


def test_exec_captures_implicit_figure_show_chaining_and_data_injection() -> None:
    res = plotato_exec(
        code="""
f, a = plt.subplots(figsize=(4.0, 2.8))
a.scatter(data["x"], data["y"], color="crimson")
a.format(xlabel="X ($x$)", ylabel="Y ($y$)")
g, b = plt.subplots(figsize=(4.0, 2.8))
result = f.show().format(suptitle="Chained")
""",
        data={"x": [1, 2, 3, 4], "y": [2, 3, 5, 4]},
        output_format="svg",
    )
    assert res["ok"] is True
    assert "<svg" in res["text"]
    assert res["inspect"]["axes"][0]["series_count"] == 1


def test_exec_isolates_rc_state_from_host() -> None:
    orig_font_size = plt.rc["font.size"]
    res = plotato_exec(
        code="""
plt.rc["font.size"] = 22.0
fig, ax = plt.subplots(figsize=(4, 3))
ax.plot([0, 1], [0, 1])
""",
        output_format="svg",
    )
    assert res["ok"] is True
    assert plt.rc["font.size"] == orig_font_size


def test_exec_security_restrictions_timeout_and_output_path_guards(
    tmp_path: Path,
) -> None:
    for bad_code in (
        "import os\nfig, ax = plt.subplots()",
        "import subprocess\nfig, ax = plt.subplots()",
        "from pathlib import Path\nfig, ax = plt.subplots()",
        "import plotato.codemode\nfig, ax = plt.subplots()",
        "from plotato import _plotato\nfig, ax = plt.subplots()",
        "open('/etc/passwd')",
        "().__class__.__bases__[0].__subclasses__()",
        "eval('1+1')",
        "fig, ax = plt.subplots()\nfig.save('/tmp/escape.png')",
        "g = (x for x in range(1))\ng.gi_frame",
    ):
        with pytest.raises(PermissionError):
            plotato_exec(code=bad_code, output_format="svg")

    with pytest.raises(TimeoutError):
        plotato_exec(code="while True:\n    pass\n", timeout_s=0.6)

    bad_fmt: Any = "bmp"
    bad_bool: Any = "false"
    bad_data: Any = [1, 2]
    with pytest.raises(ValueError):
        plotato_exec()
    with pytest.raises(ValueError):
        plotato_exec(code="fig, ax = plt.subplots()", spec="{}")
    with pytest.raises(ValueError):
        plotato_exec(code="fig, ax = plt.subplots()", output_format=bad_fmt)
    with pytest.raises(ValueError):
        plotato_exec(code="fig, ax = plt.subplots()", dpi=5000)
    with pytest.raises(TypeError):
        plotato_exec(code="fig, ax = plt.subplots()", return_base64=bad_bool)
    with pytest.raises(TypeError):
        plotato_exec(code="fig, ax = plt.subplots()", data=bad_data)

    # Missing directory equal to allowed_output_dir must be rejected up front
    missing_dir = tmp_path / "figures_missing"
    with pytest.raises((IsADirectoryError, ValueError, PermissionError)):
        plotato_exec(
            code="fig, ax = plt.subplots(); ax.plot([0, 1], [0, 1])",
            output_path=missing_dir,
            allowed_output_dir=missing_dir,
        )
    assert not missing_dir.is_file()

    # Output directory confinement & symlink escape prevention
    out_dir = tmp_path / "allowed"
    out_dir.mkdir()
    outside = tmp_path / "outside.png"
    with pytest.raises(PermissionError):
        plotato_exec(
            code="fig, ax = plt.subplots(); ax.plot([0, 1], [0, 1])",
            output_path=outside,
            allowed_output_dir=out_dir,
        )

    escape_link = out_dir / "link.png"
    escape_link.symlink_to(outside)
    with pytest.raises(PermissionError):
        plotato_exec(
            code="fig, ax = plt.subplots(); ax.plot([0, 1], [0, 1])",
            output_path=escape_link,
            allowed_output_dir=out_dir,
        )

    with pytest.raises(PermissionError):
        plotato_exec(
            code="fig, ax = plt.subplots(); ax.plot([0, 1], [0, 1])",
            output_path=out_dir / "blocked.png",
            allow_file_write=False,
        )


# ---------------------------------------------------------------------------
# 3. plotato_inspect
# ---------------------------------------------------------------------------


def test_inspect_clean_figure_and_geometric_diagnostics() -> None:
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.plot([0, 1, 2, 3], [0, 2, 1, 3], label="signal")
    ax.format(title="Clean Plot", xlabel="Time ($t$)", ylabel="Amp ($A$)")
    ax.legend()

    report = plotato_inspect(fig)
    assert report["ok"] is True
    assert report["status"] == "ok"
    assert report["figure"]["axes_count"] == 1
    assert report["figure"]["legend_count"] == 1
    assert report["axes"][0]["series_count"] == 1
    assert "Clean Plot" in report["summary"]

    report_json = plotato_inspect(fig.to_json())
    assert report_json["status"] == "ok"
    assert report_json["axes"][0]["x_bounds"] == report["axes"][0]["x_bounds"]

    # Empty axes
    empty_fig, _ = plt.subplots(figsize=(4.0, 3.0))
    assert "empty_axes" in {w["code"] for w in plotato_inspect(empty_fig)["warnings"]}

    # Well-spaced log math ticks must NOT falsely trigger crowded_x_ticks
    log_fig, log_ax = plt.subplots(figsize=(3.0, 3.0))
    ticks = [10**i for i in range(5)]
    log_ax.plot(ticks, [1, 2, 3, 4, 5])
    log_ax.format(
        xscale="log",
        xticks=ticks,
        xticklabels=["$10^{" + str(i) + "}$" for i in range(5)],
    )
    assert "crowded_x_ticks" not in {
        w["code"] for w in plotato_inspect(log_fig)["warnings"]
    }

    # Closely adjacent ticks MUST trigger crowded_x_ticks
    adj_fig, adj_ax = plt.subplots(figsize=(3.0, 3.0))
    adj_ax.plot([0, 1], [0, 1])
    adj_ax.format(xticks=[0, 0.01, 1], xticklabels=["Start", "Soon", "End"])
    assert "crowded_x_ticks" in {
        w["code"] for w in plotato_inspect(adj_fig)["warnings"]
    }

    # Degenerate 3D z_bounds
    fig3d, ax3d = plt.subplots(proj="3d", figsize=(3.0, 3.0))
    ax3d.plot3d([0, 1], [1, 2], [3, 4])
    ax3d.set_zlim(1, 1)
    rep3d = plotato_inspect(fig3d)
    assert rep3d["axes"][0]["z_bounds"] == [1.0, 1.0]
    assert "degenerate_bounds" in {w["code"] for w in rep3d["warnings"]}

    # Clipped long title
    long_fig, long_ax = plt.subplots(figsize=(3.0, 3.0))
    long_ax.plot([0, 1], [0, 1])
    long_ax.format(title="Total adoption by participants during the first ten weeks")
    assert "canvas_overflow" in {
        w["code"] for w in plotato_inspect(long_fig)["warnings"]
    }


# ---------------------------------------------------------------------------
# 4. MCP JSON-RPC 2.0 Server, Large Cache Round-Trip & Live Stdio Subprocess
# ---------------------------------------------------------------------------


def test_mcp_server_large_figure_id_round_trip_and_eviction() -> None:
    server = CodeModeServer(allow_file_write=False, max_cached_figures=1)
    res = server.call_tool(
        "plotato_exec",
        {
            "code": (
                "fig, ax = plt.subplots(figsize=(3, 3))\n"
                "ax.imshow(np.random.default_rng(42).random((800, 800)), cmap='viridis')"
            ),
            "dpi": 72,
            "return_base64": False,
        },
    )
    report = server.call_tool("plotato_inspect", {"figure_id": res["figure_id"]})
    assert report["status"] == res["inspect"]["status"]

    # Evict first figure and verify unknown/evicted figure_id returns MCP isError (not -32602)
    server.call_tool(
        "plotato_exec",
        {
            "spec": plotato_schema(topic="spec")["minimal_example"],
            "return_base64": False,
        },
    )
    evicted_reply = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {"name": "plotato_inspect", "arguments": {"figure_id": "fig_1"}},
        }
    )
    assert evicted_reply is not None
    assert "result" in evicted_reply and evicted_reply["result"]["isError"] is True


def test_mcp_server_protocol_flow_batches_and_envelope_validation() -> None:
    server = CodeModeServer(allow_file_write=False, default_timeout_s=2.5)
    messages: list[Any] = [
        {
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "clientInfo": {"name": "pytest"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        [
            {"jsonrpc": "2.0", "id": "b1", "method": "ping"},
            {"jsonrpc": "2.0", "id": "b2", "method": "ping"},
        ],
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "plotato_schema",
                "arguments": {"topic": "1d", "limit": 5},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "plotato_exec",
                "arguments": {
                    "code": "fig, ax = plt.subplots(figsize=(4, 3)); ax.plot([0, 1, 2], [1, 3, 2])",
                    "output_format": "png",
                    "dpi": 96,
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "plotato_inspect", "arguments": {"figure_id": "fig_1"}},
        },
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "plotato_exec",
                "arguments": {
                    "code": "print('before_boom')\nraise ValueError('oops')",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {"name": "nonexistent_tool", "arguments": {}},
        },
        {"jsonrpc": "2.0", "id": 9, "method": "unknown/method"},
        {"jsonrpc": "2.0", "method": 1, "params": "bar"},
        {"jsonrpc": "2.0", "id": True, "method": "ping"},
        {"jsonrpc": "2.0", "id": None, "method": "ping"},
        {"jsonrpc": "2.0", "id": 10, "method": "ping", "params": "bad"},
    ]

    stdin = io.StringIO("\n".join(json.dumps(m) for m in messages) + "\n{bad json\n")
    stdout = io.StringIO()
    assert serve_mcp(stdin=stdin, stdout=stdout, server=server) == 0

    responses = [
        json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()
    ]
    assert len(responses) == 15

    # initialize + ping + batch
    assert responses[0]["id"] == 0
    assert responses[0]["result"]["protocolVersion"] == "2025-03-26"
    assert responses[1]["id"] == 2 and responses[1]["result"] == {}
    assert isinstance(responses[2], list)
    assert [r["id"] for r in responses[2]] == ["b1", "b2"]

    # tools/list reflects custom default_timeout_s
    tools = responses[3]["result"]["tools"]
    assert [t["name"] for t in tools] == [t["name"] for t in MCP_TOOLS]
    exec_tool = next(t for t in tools if t["name"] == "plotato_exec")
    assert exec_tool["inputSchema"]["properties"]["timeout_s"]["default"] == 2.5

    # schema + exec (with native image block) + inspect
    assert json.loads(responses[4]["result"]["content"][0]["text"])["returned"] == 5
    exec_content = responses[5]["result"]["content"]
    assert responses[5]["result"]["isError"] is False
    assert len(exec_content) == 2
    meta = json.loads(exec_content[0]["text"])
    assert "data_base64" not in meta and meta["figure_id"] == "fig_1"
    assert exec_content[1]["type"] == "image"
    assert base64.b64decode(exec_content[1]["data"]).startswith(b"\x89PNG\r\n\x1a\n")
    assert json.loads(responses[6]["result"]["content"][0]["text"])["status"] == "ok"

    # Worker exception preserves stdout and traceback in MCP isError payload
    assert responses[7]["result"]["isError"] is True
    err_data = json.loads(responses[7]["result"]["content"][0]["text"])
    assert "before_boom" in err_data["stdout"]
    assert "ValueError" in err_data["traceback"]

    # Protocol errors
    assert responses[8]["error"]["code"] == -32602
    assert responses[9]["error"]["code"] == -32601
    assert responses[10]["id"] is None and responses[10]["error"]["code"] == -32600
    assert responses[11]["error"]["code"] == -32600
    assert responses[12]["error"]["code"] == -32600
    assert responses[13]["error"]["code"] == -32602
    assert responses[14]["error"]["code"] == -32700


def test_mcp_cli_subprocess_roundtrip() -> None:
    pkg_parent = str(Path(plt.__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = pkg_parent + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    req_lines = (
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18"},
            }
        )
        + "\n"
        + json.dumps([{"jsonrpc": "2.0", "id": 2, "method": "ping"}])
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
        + "\n"
    )
    proc = subprocess.run(
        [sys.executable, "-m", "plotato.codemode", "--no-file-write"],
        input=req_lines,
        text=True,
        capture_output=True,
        env=env,
        timeout=15,
        check=True,
    )
    resps = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert len(resps) == 3
    assert resps[0]["result"]["protocolVersion"] == "2025-06-18"
    # 2025-06-18 rejects JSON-RPC batches
    assert resps[1]["error"]["code"] == -32600
    assert [t["name"] for t in resps[2]["result"]["tools"]] == [
        "plotato_schema",
        "plotato_exec",
        "plotato_inspect",
    ]


def test_exec_resolves_facetgrid_result_over_earlier_figure() -> None:
    res = plotato_exec(
        code=(
            "fig = plt.figure()\n"
            "result = plt.facet(data, x='x', y='y', col='group', hue='animal', "
            "suptitle='Selected Facet')"
        ),
        data={
            "x": [1, 2, 3, 4],
            "y": [10, 20, 30, 40],
            "group": ["A", "A", "B", "B"],
            "animal": ["cat", "dog", "dog", "dog"],
        },
        output_format="svg",
    )
    assert res["ok"] is True
    assert "Selected Facet" in res["text"]
    assert res["inspect"]["figure"]["axes_count"] == 2
    assert res["inspect"]["figure"]["legend_count"] == 1
