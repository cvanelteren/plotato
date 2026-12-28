"""AST ratchet and functional tests for the encapsulated native handle bridge."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import plotato as plt
from plotato._bridge import (
    AxesBridge,
    FigureBridge,
    axes_bridge,
    figure_bridge,
    has_figure_handle,
)
from plotato._figure_core_proxies import _LiveSyncHandle
from plotato.sci_proj import (
    HyperbolicTilingSpec,
    poincare_geodesics,
    poincare_grid,
    poincare_nodes,
)

_CORE_HANDLE_OWNERS: frozenset[str] = frozenset(
    {
        "_bridge.py",
        "figure.py",
        "axes.py",
        "_layers3d.py",
    }
)


def _is_core_handle_owner(rel_path: Path) -> bool:
    """Return whether ``rel_path`` (relative to ``python/plotato``) owns raw ``_handle`` access."""
    rel_posix = rel_path.as_posix()
    if rel_posix in _CORE_HANDLE_OWNERS:
        return True
    return len(rel_path.parts) == 1 and rel_posix.startswith(("_axes_", "_figure_"))


def _find_direct_handle_attr_lines(
    source: str, filename: str = "<string>"
) -> list[int]:
    """Return sorted 1-based line numbers containing any AST ``._handle`` attribute access."""
    tree = ast.parse(source, filename=filename)
    lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "_handle":
            lines.append(int(node.lineno))
    return sorted(lines)


def test_zero_direct_handle_access_in_domain_modules() -> None:
    """Enforce zero direct ``._handle`` attribute accesses outside core owner modules."""
    pkg_root = Path(plt.__file__).resolve().parent
    py_files = sorted(pkg_root.rglob("*.py"))
    assert py_files, f"Expected Python files under {pkg_root}"

    violations: list[str] = []
    for path in py_files:
        rel = path.relative_to(pkg_root)
        if _is_core_handle_owner(rel):
            continue
        source = path.read_text(encoding="utf-8")
        hit_lines = _find_direct_handle_attr_lines(source, filename=str(path))
        if hit_lines:
            src_lines = source.splitlines()
            for lineno in hit_lines:
                snippet = src_lines[lineno - 1].strip()
                violations.append(f"{rel.as_posix()}:{lineno}: {snippet}")

    assert not violations, (
        "Direct `._handle` access found in domain module(s); route through "
        "`plotato._bridge.axes_bridge` or `plotato._bridge.figure_bridge` instead:\n"
        + "\n".join(violations)
    )


def test_ast_ratchet_catches_direct_handle_snippet() -> None:
    """Verify the AST helper flags dotted and raw ``._handle`` accesses accurately."""
    sample = (
        "def f(ax, fig):\n"
        "    ax._handle.add_line(ax._id, [0.0, 1.0], [1.0, 2.0])\n"
        "    raw = fig._handle\n"
        "    label = '_handle'\n"
        "    return raw, label, ax.handle\n"
    )
    assert _find_direct_handle_attr_lines(sample) == [2, 3]


class _SpyHandleProxy:
    """Recording proxy around a native ``FigureHandle`` for hot-swap tests."""

    def __init__(self, target: Any, tag: str) -> None:
        self._raw = target
        self.tag = tag
        self.calls: list[str] = []

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._raw, name)
        if not callable(attr):
            return attr

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            self.calls.append(name)
            return attr(*args, **kwargs)

        return _wrapped


def test_axes_and_figure_bridge_follow_mid_flight_handle_swap() -> None:
    """Prove bridge instances resolve ``figure._handle`` dynamically on every call."""
    fig, ax = plt.subplots()
    ab = axes_bridge(ax)
    fb = figure_bridge(fig)
    assert axes_bridge(ab) is ab
    assert figure_bridge(fb) is fb
    assert has_figure_handle(fig)

    orig_handle = fb.current_handle()
    spy_one = _SpyHandleProxy(orig_handle, "spy_one")
    spy_two = _SpyHandleProxy(orig_handle, "spy_two")

    # Swap fig._handle AFTER constructing both bridge instances.
    fig_any: Any = fig
    fig_any._handle = spy_one
    try:
        assert ab.current_handle() is spy_one
        assert fb.current_handle() is spy_one
        assert ab.raw_handle() is orig_handle
        assert fb.raw_handle() is orig_handle

        ab.format(xlim=(0.0, 4.0), ylim=(-1.0, 3.0))
        ab.add_line([0.0, 2.0, 4.0], [0.0, 1.5, 2.5], color="#2563eb")
        ab.add_polygon([[0.5, 0.5], [1.5, 0.5], [1.0, 1.5]], facecolor="#93c5fd")
        ab.add_annotation("probe", 1.0, 2.0)
        _ = ab.spec_meta()
        _ = ab.layout()
        _ = fb.spec_meta()
        _ = fb.layout()

        assert "format_axes" in spy_one.calls
        assert "add_line" in spy_one.calls
        assert "add_polygon" in spy_one.calls
        assert "add_annotation" in spy_one.calls
        assert "spec_meta_json" in spy_one.calls
        assert "layout_json" in spy_one.calls
        assert spy_two.calls == []

        # Swap a second time mid-flight and verify calls route exclusively to spy_two.
        before_count = len(spy_one.calls)
        fig_any._handle = spy_two
        ab.add_scatter([1.0, 3.0], [0.5, 2.0], color="#dc2626")
        _ = fb.all_axes_ids()

        assert len(spy_one.calls) == before_count
        assert "add_scatter" in spy_two.calls
        assert "all_axes_ids" in spy_two.calls

        # Verify _LiveSyncHandle wrapping also resolves dynamically and unwraps cleanly.
        live_proxy = _LiveSyncHandle(orig_handle, fig)
        fig_any._handle = live_proxy
        assert ab.current_handle() is live_proxy
        assert fb.raw_handle() is orig_handle
        assert ab.raw_handle() is orig_handle
    finally:
        fig_any._handle = orig_handle


def test_bridge_spec_meta_layout_and_drawing_calls() -> None:
    """Verify convenience wrappers, generic dispatch, and cloned-handle context manager."""
    fig, ax = plt.subplots()
    ab: AxesBridge = axes_bridge(ax)
    fb: FigureBridge = figure_bridge(fig)

    assert ab.index == int(ax._id)
    assert ab.figure is fig
    assert ab.has_method("add_line")
    assert fb.has_method("clone_handle")
    assert not ab.has_method("definitely_nonexistent_native_method")

    ab.add_line([0.0, 1.0, 2.0], [1.0, 2.0, 1.5], color="#1d4ed8", label="line")
    ab.add_scatter([0.5, 1.5], [1.2, 1.8], color="#dc2626")
    ab.add_bar([0.2, 1.2], [0.6, 0.9], color="#0f766e")
    ab.add_fill_between([0.0, 1.0, 2.0], [0.2, 0.4, 0.3], y2=[0.5, 0.7, 0.6], alpha=0.3)
    ab.add_rect(0.1, 0.1, 0.3, 0.2, facecolor="#e2e8f0")
    ab.add_circle(1.0, 1.0, 0.15, facecolor="#fde68a")
    ab.add_polygon([[1.2, 0.2], [1.6, 0.2], [1.4, 0.6]], facecolor="#ddd6fe")
    ab.add_arrow(1.5, 1.5, [1.0, 1.0], color="#111827")
    ab.add_text("hello", 0.5, 1.7, color="#111827")
    ab.add_patch("rect", 1.6, 0.8, 0.2, 0.2, facecolor="#bbf7d0")
    ab.format(title="Bridge smoke", xlabel="x", ylabel="y")

    meta = ab.spec_meta()
    full_spec = fb.spec_dict()
    layout = ab.layout()
    assert isinstance(meta, dict) and "axes" in meta
    assert isinstance(full_spec, dict) and "axes" in full_spec
    assert isinstance(layout, dict) and "axes" in layout
    assert ab.index in fb.all_axes_ids()
    assert ab.get_text_mode() == fb.get_text_mode()
    assert "<svg" in fb.to_svg()

    # Verify temporary_cloned_handle isolates mutations and restores original handles.
    orig_handle = fb.current_handle()
    with fb.temporary_cloned_handle([ax]) as tmp:
        assert tmp is not orig_handle
        assert fb.current_handle() is tmp
        assert ab.current_handle() is tmp
        ab.add_annotation("ephemeral", 0.2, 0.2)
    assert fb.current_handle() is orig_handle
    assert ab.current_handle() is orig_handle


def test_card_and_poincare_splits_work_via_bridge() -> None:
    """Verify split ``card.py`` and ``sci_proj/poincare.py`` render via the bridge."""
    fig_c, ax_c = plt.subplots()
    xs = np.linspace(0.0, 6.0, 30)
    ax_c.plot(xs, np.sin(xs), color="#2563eb")
    card_handle = plt.draw_card(
        ax_c,
        0.52,
        0.55,
        0.42,
        0.36,
        coords="axes",
        title="Summary",
        subtitle="BRIDGE",
        body="Rendered through axes_bridge.",
        footer="v0.9.0",
        accent="#2563eb",
        shadow=True,
    )
    assert isinstance(card_handle, plt.CardHandle)
    assert card_handle.title == "Summary"
    assert "<svg" in fig_c.to_svg()

    fig_p, ax_p = plt.subplots(refwidth=3.6)
    tiling: HyperbolicTilingSpec = {"p": 7, "q": 3, "depth": 2}
    angles = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False)
    pts = np.column_stack([0.55 * np.cos(angles), 0.55 * np.sin(angles)])
    edges = [(pts[i], pts[(i + 1) % 5]) for i in range(5)]
    poincare_grid(ax_p, distance_rings=[1.0, 2.0], tiling=tiling)
    poincare_geodesics(ax_p, edges, color="#0f766e")
    poincare_nodes(ax_p, pts, labels=[f"p{i}" for i in range(5)], color="#7c3aed")
    assert "<svg" in fig_p.to_svg()
