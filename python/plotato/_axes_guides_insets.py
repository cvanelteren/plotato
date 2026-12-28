"""Text repulsion, twin-y, side panels, and inset axes methods for Plotato Axes."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING, cast

from ._typing import TransformLike
import numpy as np
from ._axes_helpers import (
    _classify_transform,
    _coerce_unit_in,
    _coerce_unit_pt,
    _prefix_alt_kwargs,
    _validate_transform_object,
    _validate_transform_owner,
)
from ._typing import PanelSide
from .colors import parse_color_rgba, rgba_to_hex, set_alpha

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


class _AxesGuidesInsetsMixin(_MixinBase):
    """Text repulsion, twin-y, side panels, and inset axes methods for Plotato Axes."""

    def adjust_text(
        self,
        x: object,
        y: object,
        labels: Sequence[str],
        *,
        obstacles: object = None,
        pad_pt: float = 2.5,
        point_pad_pt: float = 4.0,
        max_iter: int = 150,
        repel_force: float = 1.0,
        pull_force: float = 0.08,
        draw_arrows: bool = True,
        arrow_color: str | None = None,
        arrow_lw: float = 0.7,
        min_arrow_len_pt: float = 6.0,
        fontsize: float | str | None = None,
        color: str | None = None,
        bold: bool = False,
        clamp_to_box: bool = True,
        **kwargs: Any,
    ) -> list[dict[str, object]]:
        """Place non-overlapping point labels with deterministic collision avoidance.

        Uses Plotato's pure-Rust iterative AABB separation and force-directed
        solver (``adjust_text`` / ``ggrepel``-style) in plot-box point coordinates,
        respecting axis scales (linear, log, symlog, etc.), clamping labels inside
        the axes frame, and drawing optional leader/callout arrows for displaced
        labels.

        Parameters
        ----------
        x : array-like of float
            1D sequence or NumPy array of horizontal anchor coordinates in data space
            aligned with ``labels``.
        y : array-like of float
            1D sequence or NumPy array of vertical anchor coordinates in data space
            aligned with ``labels``.
        labels : sequence of str
            Label text for each ``(x, y)`` anchor point.
        obstacles : array-like of shape (N, 2) or tuple of (array-like, array-like), optional
            Optional obstacle points as ``(N, 2)`` pairs or a ``(ox, oy)`` tuple.
            When ``None``, obstacle points are automatically collected from the
            scatter and line series already drawn on this axes.
        pad_pt : float, default 2.5
            Extra whitespace margin around each label bounding box in points.
        point_pad_pt : float, default 4.0
            Exclusion radius around anchor and obstacle points in points.
        max_iter : int, default 150
            Maximum number of solver iterations.
        repel_force : float, default 1.0
            Repulsion step multiplier.
        pull_force : float, default 0.08
            Gentle spring pull toward each label's anchor point.
        draw_arrows : bool, default True
            Draw leader/callout arrows from the label box edge to the anchor when
            displaced by at least ``min_arrow_len_pt``.
        arrow_color : str, optional
            Leader arrow color (defaults to a subtle slate neutral).
        arrow_lw : float, default 0.7
            Leader arrow shaft linewidth in points.
        min_arrow_len_pt : float, default 6.0
            Minimum label displacement in points before a leader arrow is emitted.
        fontsize : float or str, optional
            Label font size in points (defaults to the active theme font size).
        color : str, optional
            Label text color.
        bold : bool, default False
            Render labels in bold weight.
        clamp_to_box : bool, default True
            Clamp every label's full bounding box strictly inside the plot frame.
        **kwargs : Any
            Optional Matplotlib-compatible aliases: ``font_size``/``size``,
            ``text_color``/``c``, ``arrow_width``/``lw``/``linewidth``, and
            ``weight``/``fontweight``.

        Returns
        -------
        list[dict[str, Any]]
            Placed label metadata dicts with keys ``anchor_x``, ``anchor_y``,
            ``label_x``, ``label_y``, ``text``, ``displaced_pt``, ``needs_arrow``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(17)
        >>> x = rng.normal(0.0, 1.0, 10)
        >>> y = 0.7 * x + rng.normal(0.0, 0.3, 10)
        >>> fig, ax = plt.subplots()
        >>> ax.scatter(x, y, s=24, color="#2563eb")
        >>> placed = ax.adjust_text(x, y, [f"G{i + 1}" for i in range(x.size)])
        >>> assert len(placed) == x.size
        """
        extra = dict(kwargs)
        if fontsize is None and "font_size" in extra:
            fontsize = extra.pop("font_size")
        if fontsize is None and "size" in extra:
            fontsize = extra.pop("size")
        if color is None and "text_color" in extra:
            color = extra.pop("text_color")
        if color is None and "c" in extra:
            color = extra.pop("c")
        if "arrow_width" in extra:
            arrow_lw = float(extra.pop("arrow_width"))
        if "lw" in extra:
            arrow_lw = float(extra.pop("lw"))
        if "linewidth" in extra:
            arrow_lw = float(extra.pop("linewidth"))
        if "weight" in extra or "fontweight" in extra:
            w_val = str(extra.pop("weight", extra.pop("fontweight", ""))).lower()
            bold = bold or (
                w_val in {"bold", "semibold", "demibold", "heavy", "700", "800", "900"}
            )
        if extra:
            bad = ", ".join(sorted(extra))
            raise TypeError(f"adjust_text() got unexpected keyword argument(s): {bad}")

        xs = np.asarray(x, dtype=np.float64).ravel()
        ys = np.asarray(y, dtype=np.float64).ravel()
        lbl_list = [str(s) for s in labels]
        if xs.size != ys.size or xs.size != len(lbl_list):
            raise ValueError(
                f"adjust_text: x ({xs.size}), y ({ys.size}), and labels ({len(lbl_list)}) "
                "must have identical lengths"
            )

        obs_arr: np.ndarray | None = None
        if obstacles is not None:
            if (
                isinstance(obstacles, tuple)
                and len(obstacles) == 2
                and not np.isscalar(obstacles[0])
                and not np.isscalar(obstacles[1])
            ):
                ox = np.asarray(obstacles[0], dtype=np.float64).ravel()
                oy = np.asarray(obstacles[1], dtype=np.float64).ravel()
                if ox.size != oy.size:
                    raise ValueError(
                        f"adjust_text: obstacles tuple lengths ({ox.size}, {oy.size}) mismatch"
                    )
                obs_arr = np.column_stack([ox, oy]) if ox.size > 0 else None
            else:
                arr = np.asarray(obstacles, dtype=np.float64)
                if arr.size > 0:
                    if arr.ndim != 2 or arr.shape[1] != 2:
                        raise ValueError(
                            f"adjust_text: obstacles must have shape (N, 2) or be (ox, oy), got {arr.shape}"
                        )
                    obs_arr = np.ascontiguousarray(arr)

        fs_pt = _coerce_unit_pt(fontsize) if fontsize is not None else None
        col_str = (
            color
            if isinstance(color, str)
            else (rgba_to_hex(parse_color_rgba(color)) if color is not None else None)
        )
        arr_col_str = (
            arrow_color
            if isinstance(arrow_color, str)
            else (
                rgba_to_hex(parse_color_rgba(arrow_color))
                if arrow_color is not None
                else None
            )
        )

        placed: list[dict[str, object]] = self._handle.add_adjusted_labels(
            self._id,
            xs,
            ys,
            lbl_list,
            obstacles=obs_arr,
            pad_pt=float(pad_pt),
            point_pad_pt=float(point_pad_pt),
            max_iter=int(max_iter),
            repel_force=float(repel_force),
            pull_force=float(pull_force),
            min_arrow_len_pt=float(min_arrow_len_pt),
            draw_arrows=bool(draw_arrows),
            arrow_color=arr_col_str,
            arrow_width=float(arrow_lw),
            text_color=col_str,
            font_size=fs_pt,
            bold=bool(bold),
            clamp_to_box=bool(clamp_to_box),
        )
        if self._figure is not None:
            self._figure._notify_live_viewer()
        return placed

    def twiny(self, **kwargs: object) -> Axes:
        """Create a twin axes sharing the Y-axis with an independent top X-axis.

        Parameters
        ----------
        **kwargs : Any
            Optional UltraPlot ``altx(...)`` formatting kwargs (``xlabel``, ``xlim``,
            ``color``, ``xscale``, ``xlocator``, ``xformatter``, ``labelcolor``).

        Returns
        -------
        Axes
            Newly created twin ``Axes`` sharing this axes' Y limits.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> wl = np.linspace(400.0, 700.0, 120)
        >>> flux = np.exp(-((wl - 550.0) / 60.0) ** 2)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(wl, flux, color="#0f766e")
        >>> ax2 = ax.twiny(xlabel="Frequency ($\\nu$, THz)")
        >>> assert ax2 is not ax
        """
        try:
            twin_id = self._handle.create_twin_y(self._id, allow_multiple=True)
        except TypeError:
            twin_id = self._handle.create_twin_y(self._id)
        from .axes import Axes

        twin = Axes(self._figure, self._handle, twin_id)
        twin._is_twin_y = True
        self._twins.append(twin)
        if kwargs:
            fmt_kw = _prefix_alt_kwargs(kwargs, "x")
            if fmt_kw:
                twin.format(**fmt_kw)
        return twin

    altx = twiny

    def panel(
        self,
        side: PanelSide | str = "r",
        width: float | str | None = 0.5,
        pad: float | str | None = None,
        *,
        loc: PanelSide | str | None = None,
        share: bool | None = None,
        space: float | str | None = None,
    ) -> Axes:
        """Attach a slim marginal panel axes along one side of this axes.

        Parameters
        ----------
        side : {"r", "l", "t", "b", "right", "left", "top", "bottom"}, default "r"
            Side of the host axes where the panel is docked.
        width : float or str, default 0.5
            Panel thickness in inches or unit string (e.g. ``"1.2cm"``, ``"6em"``).
        pad : float or str, optional
            Gap between the host axes and the panel in points or unit string.
        loc : {"r", "l", "t", "b", "right", "left", "top", "bottom"}, optional
            UltraPlot alias for ``side`` taking precedence when supplied.
        share : bool, optional
            Share the parallel data axis with the host axes.
        space : float or str, optional
            UltraPlot alias for ``pad`` controlling the gap between host and panel.

        Returns
        -------
        Axes
            Newly attached marginal panel ``Axes``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(21)
        >>> x = rng.normal(0.0, 1.0, 120)
        >>> y = 0.6 * x + rng.normal(0.0, 0.5, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.scatter(x, y, s=16, color="#2563eb")
        >>> pax = ax.panel("t", width=0.6)
        >>> pax.hist(x, bins=18, color="#0f766e")
        >>> assert len(fig.to_svg()) > 0
        """
        resolved_side = loc if loc is not None else side
        eff_pad = pad if pad is not None else space
        panel_id = self._handle.create_panel(
            self._id,
            side=resolved_side,
            width_in=_coerce_unit_in(width),
            pad_pt=_coerce_unit_pt(eff_pad),
            share=bool(share) if share is not None else None,
        )
        from .axes import Axes

        pax = Axes(self._figure, self._handle, panel_id)
        side_map = {
            "l": "left",
            "left": "left",
            "r": "right",
            "right": "right",
            "t": "top",
            "top": "top",
            "b": "bottom",
            "bottom": "bottom",
        }
        norm_side = side_map.get(str(resolved_side).strip().lower(), "right")
        pax._panel_side = norm_side
        pax._panel_parent = cast("Axes", self)
        self._panel_dict.setdefault(norm_side, []).append(pax)
        return pax

    panel_axes = panel

    def inset_axes(
        self,
        bounds: Any,
        *,
        transform: TransformLike | None = None,
        indicate_zoom: bool | None = None,
        zoom: bool | None = None,
        indicator_color: str = "#22252A",
        indicator_linewidth: float | None = None,
        indicator_facecolor: str | None = None,
        indicator_dashed: bool = False,
        zoom_kw: Mapping[str, Any] | None = None,
        **extra_kwargs: object,
    ) -> Axes:
        """Create a zoomed or floating inset axes inside this axes (alias: ``ax.inset``).

        Parameters
        ----------
        bounds : sequence of 4 float or tuple of (bounds, transform)
            Inset rectangle ``[x, y, width, height]`` in host axes-fraction coordinates
            (or in data/figure coordinates when ``transform`` is specified), or a
            packaged ``(bounds, transform)`` pair.
        transform : {'axes', 'data', 'figure'} or Transform, optional
            Coordinate space interpreting ``bounds`` (defaults to host axes fraction).
        indicate_zoom : bool, optional
            Draw a zoom-region box and connector lines linking the inset to the host axes
            (defaults to ``True`` when both ``indicate_zoom`` and ``zoom`` are ``None``).
        zoom : bool, optional
            UltraPlot shorthand alias for ``indicate_zoom``.
        indicator_color : str, default '#22252A'
            Stroke color for the zoom-indicator rectangle and connector lines.
        indicator_linewidth : float, optional
            Stroke width in points for the zoom-indicator lines.
        indicator_facecolor : str, optional
            Optional translucent fill color for the highlighted zoom region.
        indicator_dashed : bool, default False
            Render zoom-indicator connector lines as dashed strokes when ``True``.
        zoom_kw : mapping, optional
            Matplotlib/UltraPlot style dict overriding zoom-indicator appearance
            (``ec``/``edgecolor``, ``fc``/``facecolor``, ``lw``/``linewidth``,
            ``ls``/``linestyle``, ``a``/``alpha``).
        **extra_kwargs : Any
            Additional projection or internal inset options such as ``proj``.

        Returns
        -------
        Axes
            Newly created inset ``Axes``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 10.0, 200)
        >>> y = np.sin(x) + 0.15 * np.sin(12.0 * x)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, y, color="#2563eb")
        >>> ix = ax.inset_axes([0.55, 0.55, 0.4, 0.38])
        >>> ix.plot(x, y, color="#2563eb")
        >>> ix.format(xlim=(2.0, 3.5))
        >>> assert len(fig.to_svg()) > 0
        """
        is_figure_artist_overlay = bool(
            extra_kwargs.pop("_is_figure_artist_overlay", False)
        )
        is_positioned_axes = bool(extra_kwargs.pop("_is_positioned_axes", False))
        # Support packaged ((x, y, w, h), transform) anchor tuple
        if (
            isinstance(bounds, (tuple, list))
            and len(bounds) == 2
            and isinstance(bounds[0], (tuple, list, np.ndarray))
            and len(bounds[0]) == 4
        ):
            bounds, transform = (
                bounds[0],
                (bounds[1] if transform is None else transform),
            )

        if len(bounds) != 4:
            raise ValueError(
                f"inset_axes bounds must have 4 elements [x, y, w, h], got {len(bounds)}"
            )

        raw_bx, raw_by, raw_bw, raw_bh = (float(b) for b in bounds)
        bx, by, bw, bh = raw_bx, raw_by, raw_bw, raw_bh
        _validate_transform_object(transform, target_ax=self, target_fig=self._figure)
        tf_kind, tf_owner = (
            ("axes", self)
            if transform is None
            else _classify_transform(transform, target_ax=self, target_fig=self._figure)
        )
        if tf_kind is not None:
            _validate_transform_owner(
                tf_kind, tf_owner, target_ax=self, target_fig=self._figure
            )
        is_data_tx = tf_kind == "data" and (tf_owner is None or tf_owner is self)
        is_geo_host = self._is_geo_projection()
        is_figure_tx = tf_kind == "figure"
        if is_data_tx:
            if is_geo_host:
                _, g_lonlim, g_latlim = self._geo_projection_info()
                xlo, xhi = g_lonlim if g_lonlim is not None else (-180.0, 180.0)
                ylo, yhi = g_latlim if g_latlim is not None else (-90.0, 90.0)
                # Ensure host Rust x_bounds/y_bounds match geo lon/lat domain for zoom indicator mapping
                self._handle.format_axes(self._id, xlim=(xlo, xhi), ylim=(ylo, yhi))
            else:
                xlo, xhi = self.get_xlim()
                ylo, yhi = self.get_ylim()
            xspan = xhi - xlo if abs(xhi - xlo) > 1e-12 else 1.0
            yspan = yhi - ylo if abs(yhi - ylo) > 1e-12 else 1.0
            bx = (bx - xlo) / xspan
            by = (by - ylo) / yspan
            bw = bw / abs(xspan)
            bh = bh / abs(yspan)
            bx = max(0.0, min(0.98, bx))
            by = max(0.0, min(0.98, by))
            bw = max(0.005, min(1.0 - bx, bw))
            bh = max(0.005, min(1.0 - by, bh))
        elif is_figure_tx:
            # Store exact figure-fraction bounds natively in Rust (`bounds_in_figure=True`)
            # so layout resolves directly against the final figure rect with zero host overhang.
            bx, by, bw, bh = raw_bx, raw_by, raw_bw, raw_bh
        elif tf_kind == "axes" and tf_owner is not None and tf_owner is not self:
            from .annotate_helpers import _get_layout_metrics_pt

            o_left, o_bot, o_w, o_h, _, _, _ = _get_layout_metrics_pt(tf_owner)
            s_left, s_bot, s_w, s_h, _, _, _ = _get_layout_metrics_pt(self)
            bx = ((o_left + raw_bx * o_w) - s_left) / s_w
            by = ((o_bot + raw_by * o_h) - s_bot) / s_h
            bw = (raw_bw * o_w) / s_w
            bh = (raw_bh * o_h) / s_h
        elif tf_kind in ("xaxis", "yaxis"):
            xlo, xhi = self.get_xlim()
            ylo, yhi = self.get_ylim()
            xspan = xhi - xlo if abs(xhi - xlo) > 1e-12 else 1.0
            yspan = yhi - ylo if abs(yhi - ylo) > 1e-12 else 1.0
            if tf_kind == "xaxis":
                bx = (raw_bx - xlo) / xspan
                bw = raw_bw / abs(xspan)
            else:
                by = (raw_by - ylo) / yspan
                bh = raw_bh / abs(yspan)

        eff_zoom = (
            True
            if (indicate_zoom is None and zoom is None)
            else bool(indicate_zoom if indicate_zoom is not None else zoom)
        )
        zk = dict(zoom_kw) if zoom_kw is not None else {}

        ec_raw = zk.get("ec", zk.get("edgecolor", zk.get("color")))
        eff_ind_color = str(ec_raw) if ec_raw is not None else str(indicator_color)

        lw_raw = zk.get("lw", zk.get("linewidth"))
        eff_ind_lw = (
            float(lw_raw)
            if lw_raw is not None
            else (
                float(indicator_linewidth) if indicator_linewidth is not None else None
            )
        )

        fc_raw = zk.get("fc", zk.get("facecolor"))
        eff_ind_fc = fc_raw if fc_raw is not None else indicator_facecolor
        a_raw = zk.get("a", zk.get("alpha"))
        # Matplotlib/UltraPlot `indicate_inset` defaults to alpha=0.5 when alpha is omitted in zoom_kw
        eff_ind_alpha = float(a_raw) if a_raw is not None else (0.5 if zk else None)
        if eff_ind_alpha is not None and eff_ind_alpha < 1.0 and ec_raw is not None:
            if str(ec_raw).strip().lower() != "none":
                eff_ind_color = set_alpha(eff_ind_color, eff_ind_alpha)
        if eff_ind_fc is not None:
            if str(eff_ind_fc).strip().lower() == "none":
                eff_ind_fc = None
            elif eff_ind_alpha is not None and eff_ind_alpha < 1.0:
                eff_ind_fc = set_alpha(eff_ind_fc, eff_ind_alpha)
            else:
                eff_ind_fc = str(eff_ind_fc)

        ls_raw = zk.get("ls", zk.get("linestyle"))
        if ls_raw is not None:
            eff_ind_dashed = str(ls_raw).strip().lower() in (
                "--",
                ":",
                "-.",
                "dashed",
                "dotted",
            )
        else:
            eff_ind_dashed = bool(indicator_dashed)

        inset_id = self._handle.create_inset(
            self._id,
            [bx, by, bw, bh],
            indicate_zoom=eff_zoom,
            indicator_color=eff_ind_color,
            indicator_linewidth=eff_ind_lw,
            indicator_facecolor=eff_ind_fc,
            indicator_dashed=eff_ind_dashed,
            bounds_in_figure=is_figure_tx,
            is_figure_artist_overlay=is_figure_artist_overlay,
            is_positioned_axes=is_positioned_axes,
        )
        from .axes import Axes

        inset_ax = Axes(self._figure, self._handle, inset_id)
        inset_ax._is_inset = True
        inset_ax._bounds_in_figure = is_figure_tx
        self._insets.append(inset_ax)
        if is_data_tx and not is_geo_host:
            self._data_insets.append((inset_ax, (raw_bx, raw_by, raw_bw, raw_bh)))
        if is_geo_host and extra_kwargs.get("proj") is None:
            # Inherit host's Geo projection on the inset in-place so handle identity is preserved
            if hasattr(self._handle, "inherit_geo_projection"):
                try:
                    self._handle.inherit_geo_projection(self._id, inset_id)
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    _LOGGER.debug(
                        "Failed to inherit geo projection on inset axes: %s", exc
                    )
        return inset_ax

    inset = inset_axes
