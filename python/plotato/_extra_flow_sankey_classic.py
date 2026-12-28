"""Classic matplotlib-style Sankey diagram rendering helpers for Plotato."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

import numpy as np

from ._extra_flow_treemap import (
    ClassicSankeyDiagram,
    _SankeyLabelProxy,
    _SankeyPatchProxy,
)

# ---------------------------------------------------------------------------
# Dual-Mode Sankey Diagram (Classic Matplotlib-style & UltraPlot Layered)
# ---------------------------------------------------------------------------

_SANKEY_STYLES: dict[str, dict[str, object]] = {
    "budget": {
        "flow_cycle": [
            "#1f4e79",
            "#2e7d32",
            "#d97706",
            "#b91c1c",
            "#0f766e",
            "#475569",
            "#7c3aed",
            "#0284c7",
        ],
        "node_facecolor": "#cbd5e1",
        "flow_alpha": 0.72,
    },
    "pastel": {
        "flow_cycle": [
            "#8ecae6",
            "#a8dadc",
            "#f4a261",
            "#e9c46a",
            "#cdb4db",
            "#b5e48c",
            "#ffafcc",
            "#bde0fe",
        ],
        "node_facecolor": "#e2e8f0",
        "flow_alpha": 0.78,
    },
    "mono": {
        "flow_cycle": [
            "#1e293b",
            "#334155",
            "#475569",
            "#64748b",
            "#94a3b8",
            "#cbd5e1",
        ],
        "node_facecolor": "#94a3b8",
        "flow_alpha": 0.70,
    },
}


def _sankey_is_layered(flows: object, nodes: object, links: object) -> bool:
    if nodes is not None or links is not None:
        return True
    if flows is None:
        return True
    if isinstance(flows, Mapping):
        return True
    if isinstance(flows, np.ndarray):
        return flows.ndim != 1
    if isinstance(flows, Sequence) and not isinstance(flows, (str, bytes)):
        for item in flows:
            if isinstance(item, (Mapping, tuple, list)):
                return True
        return False
    return False


def _render_classic_sankey(
    ax: Axes | _AxesMixinHost,
    flows: object,
    *,
    labels: Sequence[str] | None = None,
    orientations: Sequence[int] | None = None,
    trunklength: float = 1.0,
    pathlengths: float | Sequence[float] = 0.25,
    facecolor: str = "#B0C4DE",
    edgecolor: str = "#22252A",
    linewidth: float = 1.0,
    alpha: float = 0.85,
    fontsize: float = 8.5,
    format: str = "{:g}",
    unit: str = "",
    connect: object = (0, 0),
    rotation: float = 0.0,
) -> ClassicSankeyDiagram:
    """Render a classic single-node Matplotlib-style Sankey diagram natively."""
    del connect, rotation
    f_arr = np.asarray(flows, dtype=np.float64).ravel()
    n_flows = f_arr.size
    if n_flows == 0:
        raise ValueError("Classic sankey() requires non-empty numeric flows")

    orients = (
        [int(o) for o in orientations] if orientations is not None else [0] * n_flows
    )
    if len(orients) != n_flows:
        raise ValueError(
            f"orientations length ({len(orients)}) != flows length ({n_flows})"
        )

    lbls = (
        [str(l) if l is not None else "" for l in labels]
        if labels is not None
        else [""] * n_flows
    )
    if len(lbls) != n_flows:
        raise ValueError(f"labels length ({len(lbls)}) != flows length ({n_flows})")

    if isinstance(pathlengths, (int, float, np.number)):
        plens = [float(pathlengths)] * n_flows
    else:
        plens = [float(p) for p in pathlengths]

    pos_total = float(np.sum(f_arr[f_arr > 0.0]))
    neg_total = float(np.sum(-f_arr[f_arr < 0.0]))
    trunk_h = max(pos_total, neg_total, 1e-6)
    half_trunk_w = 0.5 * max(0.2, float(trunklength))

    # Draw central trunk rectangle
    trunk_poly = np.array(
        [
            [-half_trunk_w, -0.5 * trunk_h],
            [half_trunk_w, -0.5 * trunk_h],
            [half_trunk_w, 0.5 * trunk_h],
            [-half_trunk_w, 0.5 * trunk_h],
        ],
        dtype=np.float64,
    )
    ax.add_polygon(
        trunk_poly,
        facecolor=facecolor,
        edgecolor=edgecolor,
        edgewidth=float(linewidth),
        alpha=float(alpha),
    )

    label_proxies: list[_SankeyLabelProxy] = []
    in_y = 0.5 * trunk_h
    out_y = 0.5 * trunk_h
    top_x = -0.3 * half_trunk_w
    bot_x = -0.3 * half_trunk_w

    t_curve = np.linspace(0.0, 1.0, 20)
    xmin, xmax = -half_trunk_w - 0.8, half_trunk_w + 0.8
    ymin, ymax = -0.5 * trunk_h - 0.6, 0.5 * trunk_h + 0.6

    for idx in range(n_flows):
        val = float(f_arr[idx])
        ori = int(orients[idx])
        plen = plens[idx % len(plens)]
        mag = abs(val)
        if mag <= 0.0:
            continue
        is_in = val > 0.0

        if ori == 0:
            if is_in:
                y1 = in_y
                y0 = y1 - mag
                in_y = y0
                x_tip = -half_trunk_w - plen - 0.35
                x_base = -half_trunk_w
                arm = np.array([[x_tip, y0], [x_base, y0], [x_base, y1], [x_tip, y1]])
                lx, ly, ha = x_tip - 0.08, 0.5 * (y0 + y1), "right"
            else:
                y1 = out_y
                y0 = y1 - mag
                out_y = y0
                x_base = half_trunk_w
                x_tip = half_trunk_w + plen + 0.35
                arm = np.array([[x_base, y0], [x_tip, y0], [x_tip, y1], [x_base, y1]])
                lx, ly, ha = x_tip + 0.08, 0.5 * (y0 + y1), "left"
            xmin = min(xmin, float(np.min(arm[:, 0])) - 0.3)
            xmax = max(xmax, float(np.max(arm[:, 0])) + 0.3)
        elif ori > 0:
            # Top branch
            x0 = top_x
            x1 = x0 + mag * 0.45
            top_x = x1 + 0.08
            y_base = 0.5 * trunk_h
            y_tip = y_base + plen + 0.35
            xs_l = x0 + 0.15 * t_curve * t_curve
            ys_l = y_base + (y_tip - y_base) * t_curve
            xs_r = x1 + 0.15 * t_curve * t_curve
            ys_r = ys_l
            arm = np.vstack(
                [
                    np.column_stack([xs_l, ys_l]),
                    np.column_stack([xs_r[::-1], ys_r[::-1]]),
                ]
            )
            lx, ly, ha = float(xs_r[-1]) + 0.06, y_tip + 0.05, "center"
            ymax = max(ymax, y_tip + 0.35)
        else:
            # Bottom branch
            x0 = bot_x
            x1 = x0 + mag * 0.45
            bot_x = x1 + 0.08
            y_base = -0.5 * trunk_h
            y_tip = y_base - plen - 0.35
            xs_l = x0 + 0.15 * t_curve * t_curve
            ys_l = y_base + (y_tip - y_base) * t_curve
            xs_r = x1 + 0.15 * t_curve * t_curve
            ys_r = ys_l
            arm = np.vstack(
                [
                    np.column_stack([xs_l, ys_l]),
                    np.column_stack([xs_r[::-1], ys_r[::-1]]),
                ]
            )
            lx, ly, ha = float(xs_r[-1]) + 0.06, y_tip - 0.08, "center"
            ymin = min(ymin, y_tip - 0.35)

        ax.add_polygon(
            arm,
            facecolor=facecolor,
            edgecolor=edgecolor,
            edgewidth=float(linewidth),
            alpha=float(alpha),
        )
        val_str = format.format(val) if "{" in format else (format % val)
        full_txt = f"{lbls[idx]}\n{val_str}{unit}" if lbls[idx] else f"{val_str}{unit}"
        ax.text(lx, ly, full_txt, fontsize=float(fontsize), ha=ha, color="#1E2025")
        label_proxies.append(_SankeyLabelProxy(lx, ly, full_txt))

    ax.format(
        xlim=(xmin, xmax),
        ylim=(ymin, ymax),
        aspect="equal",
        grid=False,
        spines=False,
        xticks=[],
        yticks=[],
    )
    patch_proxy = _SankeyPatchProxy(
        facecolor=facecolor, edgecolor=edgecolor, linewidth=float(linewidth)
    )
    return ClassicSankeyDiagram(
        patch=patch_proxy,
        flows=[float(v) for v in f_arr],
        labels=label_proxies,
        texts=label_proxies,
        extent=(xmin, xmax, ymin, ymax),
    )
