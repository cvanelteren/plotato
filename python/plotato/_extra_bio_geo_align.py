"""Label text alignment plotting helper for Plotato."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from ._extra_helpers import _find_axes_bounds_from_layout


def align_text(
    ax: Axes,
    texts_or_points: Sequence[Any] | None = None,
    *,
    x: Sequence[float] | np.ndarray | None = None,
    y: Sequence[float] | np.ndarray | None = None,
    labels: Sequence[str] | None = None,
    max_iter: int = 60,
    pad: float = 0.03,
    arrow: bool = True,
    fontsize: float = 8.0,
    color: str = "#22252A",
) -> Any:
    r"""Iteratively repel overlapping text labels and draw subtle leader arrows to anchor points.

    Runs a deterministic box-repulsion and anchor-tether relaxation loop in
    normalized axes coordinates to separate crowded labels, then renders the
    repositioned text and optional thin leader segments back to each data anchor.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes onto which non-overlapping labels are placed.
    texts_or_points : sequence of tuple or Mapping, optional
        Label anchor specifications as ``(x, y, text)`` 3-tuples, dicts with
        ``'x'``, ``'y'``, and ``'text'``/``'label'`` keys, or ``(x, y)`` pairs
        when ``labels`` is also supplied. Omit to pass ``x``, ``y``, and ``labels``.
    x : sequence of float or ndarray, optional
        1D anchor x-coordinates used together with ``y`` and ``labels`` when
        ``texts_or_points`` is ``None``.
    y : sequence of float or ndarray, optional
        1D anchor y-coordinates aligned with ``x``.
    labels : sequence of str, optional
        Text strings aligned with ``(x, y)`` coordinates or 2-tuple entries in
        ``texts_or_points``.
    max_iter : int, default 60
        Maximum number of pairwise label-repulsion iterations to run.
    pad : float, default 0.03
        Extra collision padding around each estimated label bounding box in
        normalized axes-fraction units.
    arrow : bool, default True
        Whether to draw thin leader lines connecting displaced labels back to
        their original anchor coordinates.
    fontsize : float, default 8.0
        Font size in points for placed labels (also scales bounding-box widths).
    color : str, default '#22252A'
        Text color (hex string or named CSS color).

    Returns
    -------
    Axes
        The target axes with repelled text labels and optional leader lines added.

    Raises
    ------
    ValueError
        If ``x``/``y``/``labels`` lengths mismatch or ``labels`` is omitted when
        required.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(19)
    >>> log2fc = np.array([-2.4, -2.25, -2.1, 1.9, 2.05, 2.2]) + rng.normal(0.0, 0.02, 6)
    >>> neglogp = np.array([6.2, 6.4, 6.0, 5.8, 6.05, 5.9])
    >>> genes = ["BRCA1", "TP53", "RB1", "MYC", "EGFR", "CDK4"]
    >>> fig, ax = plt.subplots(figsize=(5.4, 3.8))
    >>> ax.scatter(log2fc, neglogp, s=36.0, color="#0072B2")
    >>> plt.align_text(ax, x=log2fc, y=neglogp, labels=genes, fontsize=8.5, pad=0.04)
    >>> ax.format(title="Repelled Hit Labels", xlabel=r"Fold change ($\log_2 \mathrm{FC}$)", ylabel=r"Significance ($-\log_{10} p$)")
    >>> fig.save("aligned_labels.svg")
    """
    anchors: list[tuple[float, float]] = []
    texts: list[str] = []

    if texts_or_points is not None:
        items = list(texts_or_points)
        for i, item in enumerate(items):
            if isinstance(item, Mapping):
                anchors.append((float(item["x"]), float(item["y"])))
                texts.append(str(item.get("text", item.get("label", ""))))
            elif len(item) >= 3:
                anchors.append((float(item[0]), float(item[1])))
                texts.append(str(item[2]))
            elif len(item) == 2:
                anchors.append((float(item[0]), float(item[1])))
                if labels is not None and i < len(labels):
                    texts.append(str(labels[i]))
                else:
                    raise ValueError(
                        "align_text() requires `labels=` when passing (x, y) pairs"
                    )
            else:
                raise ValueError(f"Unsupported entry in texts_or_points: {item!r}")
    elif x is not None and y is not None:
        xs = np.asarray(x, dtype=np.float64).ravel()
        ys = np.asarray(y, dtype=np.float64).ravel()
        if xs.size != ys.size:
            raise ValueError(
                f"align_text() x length ({xs.size}) != y length ({ys.size})"
            )
        if labels is None:
            raise ValueError("align_text() requires `labels=` when passing x and y")
        lbl_list = list(labels)
        if len(lbl_list) != xs.size:
            raise ValueError(
                f"align_text() labels length ({len(lbl_list)}) != points ({xs.size})"
            )
        for xi, yi, lbl in zip(xs, ys, lbl_list):
            if math.isfinite(float(xi)) and math.isfinite(float(yi)):
                anchors.append((float(xi), float(yi)))
                texts.append(str(lbl))
    else:
        return ax

    n = len(anchors)
    if n == 0:
        return ax

    anc = np.asarray(anchors, dtype=np.float64)
    bounds = _find_axes_bounds_from_layout(ax)
    if bounds is not None:
        (xmin, xmax), (ymin, ymax) = bounds
    else:
        xmin, xmax = float(np.min(anc[:, 0])), float(np.max(anc[:, 0]))
        ymin, ymax = float(np.min(anc[:, 1])), float(np.max(anc[:, 1]))

    x_span = (
        xmax - xmin if (xmax - xmin) > 1e-12 else max(1.0, float(np.ptp(anc[:, 0])))
    )
    y_span = (
        ymax - ymin if (ymax - ymin) > 1e-12 else max(1.0, float(np.ptp(anc[:, 1])))
    )

    # Normalized isotropic coordinates in [0, 1] x [0, 1]
    ax_n = np.column_stack([(anc[:, 0] - xmin) / x_span, (anc[:, 1] - ymin) / y_span])
    pos_n = ax_n.copy()

    # Deterministic small spiral nudge for coincident anchors so repulsion has a gradient.
    for i in range(n):
        for j in range(i):
            if (
                abs(pos_n[i, 0] - pos_n[j, 0]) < 1e-6
                and abs(pos_n[i, 1] - pos_n[j, 1]) < 1e-6
            ):
                ang = 2.399963229728653 * float(i)  # golden angle
                pos_n[i, 0] += 0.015 * math.cos(ang)
                pos_n[i, 1] += 0.015 * math.sin(ang)

    fs_scale = float(fontsize) / 8.0
    half_pad = 0.5 * float(pad)
    hw = np.array(
        [max(0.025, 0.0085 * max(1, len(t)) * fs_scale) + half_pad for t in texts],
        dtype=np.float64,
    )
    hh = np.array(
        [max(0.020, 0.019 * fs_scale) + half_pad for _ in texts], dtype=np.float64
    )

    for _ in range(max(1, int(max_iter))):
        forces = np.zeros_like(pos_n)
        any_overlap = False
        for i in range(n):
            for j in range(i + 1, n):
                dx = float(pos_n[i, 0] - pos_n[j, 0])
                dy = float(pos_n[i, 1] - pos_n[j, 1])
                ox = float(hw[i] + hw[j]) - abs(dx)
                oy = float(hh[i] + hh[j]) - abs(dy)
                if ox > 0.0 and oy > 0.0:
                    any_overlap = True
                    sx = 1.0 if dx >= 0.0 else -1.0
                    sy = 1.0 if dy >= 0.0 else -1.0
                    if ox < oy:
                        push_x = 0.52 * ox * sx
                        push_y = 0.14 * oy * sy
                    else:
                        push_x = 0.14 * ox * sx
                        push_y = 0.52 * oy * sy
                    forces[i, 0] += push_x
                    forces[j, 0] -= push_x
                    forces[i, 1] += push_y
                    forces[j, 1] -= push_y

        # Gentle tether toward each anchor point
        forces += 0.08 * (ax_n - pos_n)
        pos_n += forces
        pos_n = np.clip(pos_n, -0.05, 1.05)
        if not any_overlap:
            break

    final_x = xmin + pos_n[:, 0] * x_span
    final_y = ymin + pos_n[:, 1] * y_span

    for i in range(n):
        lx, ly = float(final_x[i]), float(final_y[i])
        ax_x, ax_y = float(anc[i, 0]), float(anc[i, 1])
        disp = math.hypot(
            float(pos_n[i, 0] - ax_n[i, 0]), float(pos_n[i, 1] - ax_n[i, 1])
        )
        if arrow and disp > 0.012:
            ax.annotate(
                "",
                xy=(ax_x, ax_y),
                xytext=(lx, ly),
                arrowprops={
                    "color": "#7a8288",
                    "lw": 0.65,
                    "head_length": 3.5,
                    "head_width": 2.4,
                },
            )
        ax.text(lx, ly, texts[i], fontsize=float(fontsize), color=color, ha="center")
    return ax
