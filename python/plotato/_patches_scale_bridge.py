"""Cartesian axis scale transforms and fancy-arrow display geometry."""

from __future__ import annotations

import math
from typing import Any, TYPE_CHECKING
from ._typing import TransformLike

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost, _FigureMixinHost
    from .axes import Axes
    from .figure import Figure

import numpy as np

from ._patches_coerce import _transform_points_with_state
from ._patches_curves import _quadratic_bezier_points, _quadratic_bezier_tangent
from ._spec_tree import find_axes_layout_with_host as _find_axes_layout_with_host
from ._spec_tree import find_axes_spec_with_host as _find_axes_spec_and_host
from ._spec_tree import iter_live_axes as _iter_live_axes


def _scale_forward_scalar(v: float, scale_spec: object) -> float:
    """Forward scale transform matching `plotato-core/src/scale.rs`."""
    if not math.isfinite(v):
        return math.nan
    if scale_spec is None or scale_spec == "Linear":
        return v
    if isinstance(scale_spec, dict):
        if "Log" in scale_spec:
            base = float(scale_spec["Log"].get("base", 10.0))
            if v <= 0.0 or not (math.isfinite(base) and base > 1.0):
                return math.nan
            return math.log(v) / math.log(base)
        if "Symlog" in scale_spec:
            cfg = scale_spec["Symlog"]
            lt = max(abs(float(cfg.get("linthresh", 1.0))), 1e-12)
            ls = float(cfg.get("linscale", 1.0))
            if not (math.isfinite(ls) and ls > 0.0):
                ls = 1.0
            b = float(cfg.get("base", 10.0))
            if not (math.isfinite(b) and b > 1.0 + 1e-9):
                b = 10.0
            if abs(v) <= lt:
                return (v / lt) * ls
            sign = 1.0 if v >= 0.0 else -1.0
            return sign * (ls + math.log(abs(v) / lt) / math.log(b))
        if "Power" in scale_spec:
            cfg = scale_spec["Power"]
            g = float(cfg.get("gamma", 1.0))
            if not (math.isfinite(g) and g > 0.0):
                return v
            if cfg.get("inverse", False):
                g = 1.0 / g
            if v == 0.0:
                return 0.0
            return math.copysign(abs(v) ** g, v)
        if "Asinh" in scale_spec:
            lw = max(abs(float(scale_spec["Asinh"].get("linear_width", 1.0))), 1e-12)
            return math.asinh(v / lw)
        if "MercatorLat" in scale_spec:
            th = max(
                1.0,
                min(89.9, abs(float(scale_spec["MercatorLat"].get("thresh", 85.0)))),
            )
            clamped = min(max(v, -th), th)
            return math.log(math.tan(0.25 * math.pi + 0.5 * math.radians(clamped)))
    if scale_spec == "Logit":
        p = min(max(v, 1e-12), 1.0 - 1e-12)
        return math.log(p / (1.0 - p))
    if scale_spec == "Inverse":
        if v <= 0.0:
            return math.nan
        return -1.0 / v
    if scale_spec == "SineLat":
        clamped = min(max(v, -90.0), 90.0)
        return math.sin(math.radians(clamped))
    return v


def _scale_inverse_scalar(t: float, scale_spec: object) -> float:
    """Inverse scale transform matching `plotato-core/src/scale.rs`."""
    if not math.isfinite(t):
        return math.nan
    if scale_spec is None or scale_spec == "Linear":
        return t
    if isinstance(scale_spec, dict):
        if "Log" in scale_spec:
            base = float(scale_spec["Log"].get("base", 10.0))
            if not (math.isfinite(base) and base > 1.0):
                return math.nan
            # Clamp exponent to avoid overflow on extreme extrapolation
            exp_clamped = min(max(t, -300.0), 300.0)
            return base**exp_clamped
        if "Symlog" in scale_spec:
            cfg = scale_spec["Symlog"]
            lt = max(abs(float(cfg.get("linthresh", 1.0))), 1e-12)
            ls = float(cfg.get("linscale", 1.0))
            if not (math.isfinite(ls) and ls > 0.0):
                ls = 1.0
            b = float(cfg.get("base", 10.0))
            if not (math.isfinite(b) and b > 1.0 + 1e-9):
                b = 10.0
            if abs(t) <= ls:
                return (t / ls) * lt
            sign = 1.0 if t >= 0.0 else -1.0
            exp_clamped = min(abs(t) - ls, 300.0)
            return sign * lt * (b**exp_clamped)
        if "Power" in scale_spec:
            cfg = scale_spec["Power"]
            g = float(cfg.get("gamma", 1.0))
            if not (math.isfinite(g) and g > 0.0):
                return t
            if not cfg.get("inverse", False):
                g = 1.0 / g
            if t == 0.0:
                return 0.0
            return math.copysign(abs(t) ** g, t)
        if "Asinh" in scale_spec:
            lw = max(abs(float(scale_spec["Asinh"].get("linear_width", 1.0))), 1e-12)
            tc = min(max(t, -50.0), 50.0)
            return lw * math.sinh(tc)
        if "MercatorLat" in scale_spec:
            tc = min(max(t, -50.0), 50.0)
            return math.degrees(2.0 * math.atan(math.exp(tc)) - 0.5 * math.pi)
    if scale_spec == "Logit":
        tc = min(max(t, -50.0), 50.0)
        return 1.0 / (1.0 + math.exp(-tc))
    if scale_spec == "Inverse":
        if t >= 0.0:
            return math.nan
        return -1.0 / t
    if scale_spec == "SineLat":
        return math.degrees(math.asin(min(max(t, -1.0), 1.0)))
    return t


def _extract_cartesian_transform_state(
    spec_doc: dict[str, Any],
    layout_doc: dict[str, Any],
    axes_id: int,
) -> dict[str, Any] | None:
    """Build exact plot-box, scale, bounds, and inversion metadata for `axes_id`."""
    ax_spec, host_spec, spec_tw = _find_axes_spec_and_host(spec_doc, axes_id)
    if ax_spec is None:
        return None
    proj = ax_spec.get("projection", "Cartesian2D")
    if proj != "Cartesian2D":
        return None

    ax_lay, host_lay, lay_tw = _find_axes_layout_with_host(layout_doc, axes_id)
    if ax_lay is None:
        return None

    tw_kind = lay_tw or spec_tw
    cfg = ax_spec.get("config") or {}
    host_cfg = (host_spec.get("config") or {}) if host_spec is not None else {}

    if host_lay is not None and tw_kind in ("TwinX", "TwinY"):
        pb = host_lay.get("plot_box") or {}
        own_bounds = ax_lay.get("bounds")
        if tw_kind == "TwinX":
            xb = host_lay.get("x_bounds")
            yb = own_bounds
            xscale = host_cfg.get("xscale", "Linear")
            yscale = cfg.get("yscale", "Linear")
            invert_x = bool(host_cfg.get("invert_x", False))
            invert_y = bool(cfg.get("invert_y", False))
        else:
            xb = own_bounds
            yb = host_lay.get("y_bounds")
            xscale = cfg.get("xscale", "Linear")
            yscale = host_cfg.get("yscale", "Linear")
            invert_x = bool(cfg.get("invert_x", False))
            invert_y = bool(host_cfg.get("invert_y", False))
    else:
        pb = ax_lay.get("plot_box") or {}
        xb = ax_lay.get("x_bounds")
        yb = ax_lay.get("y_bounds")
        xscale = cfg.get("xscale", "Linear")
        yscale = cfg.get("yscale", "Linear")
        invert_x = bool(cfg.get("invert_x", False))
        invert_y = bool(cfg.get("invert_y", False))

    width_pt = float(pb.get("width", 0.0))
    height_pt = float(pb.get("height", 0.0))
    if not (
        math.isfinite(width_pt)
        and width_pt > 1.0
        and math.isfinite(height_pt)
        and height_pt > 1.0
        and isinstance(xb, (list, tuple))
        and len(xb) == 2
        and isinstance(yb, (list, tuple))
        and len(yb) == 2
    ):
        return None
    x0, x1 = float(xb[0]), float(xb[1])
    y0, y1 = float(yb[0]), float(yb[1])
    fx0 = _scale_forward_scalar(x0, xscale)
    fx1 = _scale_forward_scalar(x1, xscale)
    fy0 = _scale_forward_scalar(y0, yscale)
    fy1 = _scale_forward_scalar(y1, yscale)
    if not (
        math.isfinite(fx0)
        and math.isfinite(fx1)
        and abs(fx1 - fx0) > 1e-15
        and math.isfinite(fy0)
        and math.isfinite(fy1)
        and abs(fy1 - fy0) > 1e-15
    ):
        return None

    return {
        "width_pt": width_pt,
        "height_pt": height_pt,
        "x0": x0,
        "x1": x1,
        "y0": y0,
        "y1": y1,
        "fx0": fx0,
        "fx1": fx1,
        "fy0": fy0,
        "fy1": fy1,
        "xscale": xscale,
        "yscale": yscale,
        "invert_x": invert_x,
        "invert_y": invert_y,
        "layout_key": (
            round(width_pt, 4),
            round(height_pt, 4),
            round(x0, 9),
            round(x1, 9),
            round(y0, 9),
            round(y1, 9),
            repr(xscale),
            repr(yscale),
            invert_x,
            invert_y,
        ),
    }


def _display_to_data_pt(
    px: float, py: float, state: dict[str, Any]
) -> tuple[float, float]:
    """Map display Y-up point `(px, py)` in `[0, W] x [0, H]` back to data `(xd, yd)`."""
    ux = px / state["width_pt"]
    uy = py / state["height_pt"]
    if state["invert_x"]:
        ux = 1.0 - ux
    if state["invert_y"]:
        uy = 1.0 - uy
    fx = state["fx0"] + ux * (state["fx1"] - state["fx0"])
    fy = state["fy0"] + uy * (state["fy1"] - state["fy0"])
    return (
        _scale_inverse_scalar(fx, state["xscale"]),
        _scale_inverse_scalar(fy, state["yscale"]),
    )


def _data_to_display_pt(
    xd: float,
    yd: float,
    state: dict[str, Any],
    *,
    is_axes_transform: bool = False,
    transform: TransformLike | None = None,
    ax: Axes | _AxesMixinHost | None = None,
) -> tuple[float, float]:
    """Map data ``(xd, yd)`` (or axes/figure/blended transform coords) to display Y-up point ``(px, py)``."""
    if transform is not None and ax is not None and not is_axes_transform:
        conv = _transform_points_with_state(ax, [(xd, yd)], transform, state=state)
        xd, yd = conv[0]
    if is_axes_transform:
        return (xd * state["width_pt"], yd * state["height_pt"])
    fx = _scale_forward_scalar(xd, state["xscale"])
    fy = _scale_forward_scalar(yd, state["yscale"])
    ux = (fx - state["fx0"]) / (state["fx1"] - state["fx0"])
    uy = (fy - state["fy0"]) / (state["fy1"] - state["fy0"])
    if state["invert_x"]:
        ux = 1.0 - ux
    if state["invert_y"]:
        uy = 1.0 - uy
    return (ux * state["width_pt"], uy * state["height_pt"])


def _compute_fancy_arrow_display_geometry(
    *,
    pos_a: tuple[float, float],
    pos_b: tuple[float, float],
    is_axes_transform: bool,
    rad: float,
    head_a: bool,
    head_b: bool,
    filled: bool,
    hl_pt: float,
    hw_half_pt: float,
    shrink_a: float,
    shrink_b: float,
    state: dict[str, object],
    transform: TransformLike | None = None,
    ax: Axes | _AxesMixinHost | None = None,
) -> dict[str, Any] | None:
    """Compute signed display-point Bezier shaft, exact arc-length shrink, and arrowheads."""
    pa = _data_to_display_pt(
        pos_a[0],
        pos_a[1],
        state,
        is_axes_transform=is_axes_transform,
        transform=transform,
        ax=ax,
    )
    pb = _data_to_display_pt(
        pos_b[0],
        pos_b[1],
        state,
        is_axes_transform=is_axes_transform,
        transform=transform,
        ax=ax,
    )
    if not (
        math.isfinite(pa[0])
        and math.isfinite(pa[1])
        and math.isfinite(pb[0])
        and math.isfinite(pb[1])
    ):
        return None

    dx_pt = pb[0] - pa[0]
    dy_pt = pb[1] - pa[1]
    chord_pt = math.hypot(dx_pt, dy_pt)
    if chord_pt <= 1e-9:
        return None

    # Matplotlib `arc3,rad=...` quadratic Bezier control point in display Y-up space:
    # rad > 0 bows clockwise/downward for left-to-right arrows, and upward when reversed/inverted.
    is_curved = abs(rad) > 1e-9
    ctrl = (
        0.5 * (pa[0] + pb[0]) + rad * dy_pt,
        0.5 * (pa[1] + pb[1]) - rad * dx_pt,
    )

    if is_curved:
        n_dense = 256
        t_dense = np.linspace(0.0, 1.0, n_dense + 1)
        u_dense = 1.0 - t_dense
        xs_d = (
            u_dense * u_dense * pa[0]
            + 2.0 * u_dense * t_dense * ctrl[0]
            + t_dense * t_dense * pb[0]
        )
        ys_d = (
            u_dense * u_dense * pa[1]
            + 2.0 * u_dense * t_dense * ctrl[1]
            + t_dense * t_dense * pb[1]
        )
        seg_lens = np.hypot(np.diff(xs_d), np.diff(ys_d))
        cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
        total_len = float(cum[-1])
        if total_len <= 1e-9:
            return None
        sa = max(0.0, shrink_a)
        sb = max(0.0, shrink_b)
        if sa + sb > 0.85 * total_len:
            sc = (0.85 * total_len) / (sa + sb)
            sa *= sc
            sb *= sc
        s_start = sa
        s_end = total_len - sb
        trimmed_len = max(0.0, s_end - s_start)
        t_start = float(np.interp(s_start, cum, t_dense))
        t_end = float(np.interp(s_end, cum, t_dense))

        def _eval_pt(t_val: float) -> tuple[float, float]:
            u_val = 1.0 - t_val
            return (
                u_val * u_val * pa[0]
                + 2.0 * u_val * t_val * ctrl[0]
                + t_val * t_val * pb[0],
                u_val * u_val * pa[1]
                + 2.0 * u_val * t_val * ctrl[1]
                + t_val * t_val * pb[1],
            )

        tip_a_pt = _eval_pt(t_start)
        tip_b_pt = _eval_pt(t_end)
        tan_b_raw = _quadratic_bezier_tangent(pa, ctrl, pb, t_end)
        tan_a_raw = _quadratic_bezier_tangent(pa, ctrl, pb, t_start)
        tan_a_raw = (-tan_a_raw[0], -tan_a_raw[1])

        # For filled heads, pull shaft ends slightly back inside the head so line caps don't poke past the tip.
        s_shaft_start = s_start + (
            min(0.55 * hl_pt, 0.35 * trimmed_len) if (filled and head_a) else 0.0
        )
        s_shaft_end = s_end - (
            min(0.55 * hl_pt, 0.35 * trimmed_len) if (filled and head_b) else 0.0
        )
        if s_shaft_end > s_shaft_start + 1e-6:
            ts0 = float(np.interp(s_shaft_start, cum, t_dense))
            ts1 = float(np.interp(s_shaft_end, cum, t_dense))
            shaft_pts_pt = _quadratic_bezier_points(
                pa, ctrl, pb, n=48, t_start=ts0, t_end=ts1
            )
        else:
            shaft_pts_pt = [tip_a_pt, tip_b_pt]
    else:
        total_len = chord_pt
        sa = max(0.0, shrink_a)
        sb = max(0.0, shrink_b)
        if sa + sb > 0.85 * total_len:
            sc = (0.85 * total_len) / (sa + sb)
            sa *= sc
            sb *= sc
        t_start = sa / total_len
        t_end = 1.0 - sb / total_len
        trimmed_len = max(0.0, total_len - sa - sb)
        tip_a_pt = (pa[0] + dx_pt * t_start, pa[1] + dy_pt * t_start)
        tip_b_pt = (pa[0] + dx_pt * t_end, pa[1] + dy_pt * t_end)
        tan_b_raw = (dx_pt, dy_pt)
        tan_a_raw = (-dx_pt, -dy_pt)
        # For filled heads rendered via shaft+polygon, pull shaft ends slightly back inside
        # the head so line caps/edges do not poke past the tip or paint over head fill.
        s_shaft_start = sa + (
            min(0.55 * hl_pt, 0.35 * trimmed_len) if (filled and head_a) else 0.0
        )
        s_shaft_end = (total_len - sb) - (
            min(0.55 * hl_pt, 0.35 * trimmed_len) if (filled and head_b) else 0.0
        )
        if s_shaft_end > s_shaft_start + 1e-6:
            ts0 = s_shaft_start / total_len
            ts1 = s_shaft_end / total_len
            shaft_a_pt = (pa[0] + dx_pt * ts0, pa[1] + dy_pt * ts0)
            shaft_b_pt = (pa[0] + dx_pt * ts1, pa[1] + dy_pt * ts1)
        else:
            shaft_a_pt = tip_a_pt
            shaft_b_pt = tip_b_pt
        nonlinear = state["xscale"] not in (None, "Linear") or state["yscale"] not in (
            None,
            "Linear",
        )
        n_seg = 16 if nonlinear else 2
        shaft_pts_pt = [
            (
                shaft_a_pt[0] + (shaft_b_pt[0] - shaft_a_pt[0]) * (i / n_seg),
                shaft_a_pt[1] + (shaft_b_pt[1] - shaft_a_pt[1]) * (i / n_seg),
            )
            for i in range(n_seg + 1)
        ]

    def _head_pts_data(
        tip_pt: tuple[float, float], tan_raw: tuple[float, float]
    ) -> list[tuple[float, float]] | None:
        mag = math.hypot(tan_raw[0], tan_raw[1])
        if mag <= 1e-12:
            return None
        ux = tan_raw[0] / mag
        uy = tan_raw[1] / mag
        px = -uy
        py = ux
        left_pt = (
            tip_pt[0] - ux * hl_pt + px * hw_half_pt,
            tip_pt[1] - uy * hl_pt + py * hw_half_pt,
        )
        right_pt = (
            tip_pt[0] - ux * hl_pt - px * hw_half_pt,
            tip_pt[1] - uy * hl_pt - py * hw_half_pt,
        )
        pts_pt = [tip_pt, left_pt, right_pt] if filled else [left_pt, tip_pt, right_pt]
        pts_d = [_display_to_data_pt(p[0], p[1], state) for p in pts_pt]
        if not all(math.isfinite(x) and math.isfinite(y) for x, y in pts_d):
            return None
        return pts_d

    shaft_data = [_display_to_data_pt(p[0], p[1], state) for p in shaft_pts_pt]
    shaft_data = [
        (x, y) for x, y in shaft_data if math.isfinite(x) and math.isfinite(y)
    ]
    sa_data = _display_to_data_pt(tip_a_pt[0], tip_a_pt[1], state)
    sb_data = _display_to_data_pt(tip_b_pt[0], tip_b_pt[1], state)
    mid_pt = (0.5 * (tip_a_pt[0] + tip_b_pt[0]), 0.5 * (tip_a_pt[1] + tip_b_pt[1]))
    mid_data = _display_to_data_pt(mid_pt[0], mid_pt[1], state)

    return {
        "sa_data": sa_data,
        "sb_data": sb_data,
        "mid_data": mid_data,
        "shaft_data": shaft_data,
        "head_b_data": _head_pts_data(tip_b_pt, tan_b_raw) if head_b else None,
        "head_a_data": _head_pts_data(tip_a_pt, tan_a_raw) if head_a else None,
    }


def _register_fancy_arrow_record(
    ax: Axes | _AxesMixinHost, record: dict[str, object]
) -> None:
    """Attach a live `FancyArrowPatch` record on `ax` and register `ax` on its parent figure."""
    if not hasattr(ax, "_fancy_arrows"):
        ax._fancy_arrows = []
    ax._fancy_arrows.append(record)
    fig = getattr(ax, "_figure", None)
    if fig is not None:
        tracked = getattr(fig, "_fancy_arrow_axes", None)
        if tracked is None:
            tracked = []
            fig._fancy_arrow_axes = tracked
        if not any(existing is ax for existing in tracked):
            tracked.append(ax)


def _collect_live_figure_axes(fig: Figure | _FigureMixinHost) -> list[Any]:
    """Return all live Axes objects currently attached to `fig`'s active handle."""
    fig_handle = getattr(fig, "_handle", None)
    if fig_handle is None:
        return []
    for attr, rec_attr in (
        ("_fancy_arrow_axes", "_fancy_arrows"),
        ("_transformed_patch_axes", "_transformed_patches"),
    ):
        tracked = getattr(fig, attr, None)
        if isinstance(tracked, list):
            setattr(
                fig,
                attr,
                [
                    a
                    for a in tracked
                    if getattr(a, "_handle", None) is fig_handle
                    and getattr(a, "_figure", None) is fig
                    and getattr(a, rec_attr, None)
                ],
            )
    return _iter_live_axes(
        fig,
        extra_fig_attrs=("_fancy_arrow_axes", "_transformed_patch_axes"),
        match_handle=True,
    )
