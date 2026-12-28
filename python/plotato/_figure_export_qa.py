"""QA check, CVD simulation, and spec reconstruction methods for Plotato Figure."""

from __future__ import annotations

import logging

import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TYPE_CHECKING, cast
from ._plotato import FigureHandle
from .axes import Axes

if TYPE_CHECKING:
    from .cvd import CheckReport
    from .figure import Figure


if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


class _FigureExportQaMixin(_MixinBase):
    """QA check, CVD simulation, and spec reconstruction methods for Plotato Figure."""

    def _preview_legend_slot(
        self, target_key: object, slot: dict[str, object] | None
    ) -> dict[str, Any] | None:
        """`legend_text_info` of a pending `queue=True` legend slot, as it will export.

        Flushes a detached snapshot (never `self`) and reads the guide the slot emits.
        """
        if slot is None:
            return None
        captured: list[int] = []
        snap = self._snapshot_flushed_handle(_capture_slot=slot, _captured=captured)
        if not captured:
            return None
        return snap.legend_text_info(guide_index=int(captured[0]))

    def _snapshot_flushed_handle(
        self,
        _capture_slot: Mapping[str, object] | None = None,
        _captured: list[int] | None = None,
    ) -> FigureHandle:
        """Return a detached `FigureHandle` with deferred guides flushed WITHOUT mutating `self`."""
        from ._spec_tree import iter_live_axes

        all_axes: list[Axes] = iter_live_axes(cast("Figure", self))

        orig_handle = self._handle
        tmp_handle = orig_handle.clone_handle()
        orig_axes_handles = [(a, a._handle) for a in all_axes]
        orig_guide_queue = self._guide_queue
        orig_pending_1d = self._pending_1d_colorbars
        orig_last_legend = self._last_legend_entries
        orig_axes_last_legend = [
            (a, getattr(a, "_last_legend_entries", None)) for a in all_axes
        ]
        orig_axes_refs = [(a, getattr(a, "_last_legend_ref", None)) for a in all_axes]
        orig_fig_ref = getattr(self, "_last_legend_ref", None)
        orig_stale = self.stale
        orig_fancy = [
            (a, a._fancy_arrows) for a in all_axes if getattr(a, "_fancy_arrows", None)
        ]
        orig_custom = [
            (a, a._custom_arrows)
            for a in all_axes
            if getattr(a, "_custom_arrows", None)
        ]
        orig_tp = [
            (a, a._transformed_patches)
            for a in all_axes
            if getattr(a, "_transformed_patches", None)
        ]
        orig_ba = [
            (a, a._blended_annotations)
            for a in all_axes
            if getattr(a, "_blended_annotations", None)
        ]
        orig_scatter_pins = [
            (
                a,
                getattr(a, "_scatter_pinned_xlim", None),
                getattr(a, "_scatter_pinned_ylim", None),
            )
            for a in all_axes
        ]

        try:
            self._handle = tmp_handle
            for a in all_axes:
                a._handle = tmp_handle

            from .legends import _copy_text_colors

            self._guide_queue = {
                k: {
                    **slot,
                    "kw": dict(slot.get("kw", {})),
                    "entries": list(slot.get("entries", ())),
                    "auto_axes_ids": list(slot.get("auto_axes_ids", ())),
                    "proxies": [],
                    "on_flush": (
                        [_captured.append]
                        if slot is _capture_slot and _captured is not None
                        else []
                    ),
                    "text_colors": _copy_text_colors(slot.get("text_colors")),
                }
                for k, slot in orig_guide_queue.items()
            }
            self._pending_1d_colorbars = {
                k: {**slot, "kw": dict(slot.get("kw", {})), "proxies": []}
                for k, slot in orig_pending_1d.items()
            }
            for a, recs in orig_fancy:
                a._fancy_arrows = [{**r, "owner_handle": tmp_handle} for r in recs]
            for a, recs in orig_custom:
                a._custom_arrows = [dict(r) for r in recs]
            for a, recs in orig_tp:
                a._transformed_patches = [
                    {**r, "owner_handle": tmp_handle, "layout_key": None} for r in recs
                ]
            for a, recs in orig_ba:
                a._blended_annotations = [
                    {**r, "owner_handle": tmp_handle, "layout_key": None} for r in recs
                ]

            self._flush_guide_queue()
            return self._handle
        finally:
            self._handle = orig_handle
            for a, h in orig_axes_handles:
                a._handle = h
            self._guide_queue = orig_guide_queue
            self._pending_1d_colorbars = orig_pending_1d
            self._last_legend_entries = orig_last_legend
            for a, le in orig_axes_last_legend:
                try:
                    a._last_legend_entries = le
                except (AttributeError, TypeError) as _exc:
                    _LOGGER.debug(
                        "_figure_export_qa._snapshot_flushed_handle: suppressed %s: %s",
                        type(_exc).__name__,
                        _exc,
                    )
            for a, r in orig_axes_refs:
                try:
                    a._last_legend_ref = r
                except (AttributeError, TypeError) as _exc:
                    _LOGGER.debug(
                        "_figure_export_qa._snapshot_flushed_handle: suppressed %s: %s",
                        type(_exc).__name__,
                        _exc,
                    )
            self._last_legend_ref = orig_fig_ref
            self.stale = orig_stale
            for a, recs in orig_fancy:
                a._fancy_arrows = recs
            for a, recs in orig_custom:
                a._custom_arrows = recs
            for a, recs in orig_tp:
                a._transformed_patches = recs
            for a, recs in orig_ba:
                a._blended_annotations = recs
            for a, px, py in orig_scatter_pins:
                a._scatter_pinned_xlim = px
                a._scatter_pinned_ylim = py

    def check(
        self,
        *,
        journal: str | Mapping[str, object] | None = None,
        strict: bool = False,
        cvd: bool = True,
        cvd_severity: float = 1.0,
        min_font_pt: float | None = None,
        min_contrast: float = 3.0,
        min_series_contrast: float = 1.5,
        min_cvd_delta_e: float = 12.0,
    ) -> CheckReport:
        """Audit this figure with Plotato's pure-Rust publication QA & accessibility engine.

        Checks overlapping text/tick/legend/annotation bounding boxes, canvas clipping,
        minimum readable font sizes, WCAG 2.1 text and series contrast, CVD palette
        separability, rainbow colormap risk, journal/page column width and height
        compliance, missing axis labels, panel overlaps, and legend completeness.
        Does not mutate the live figure or flush pending guide queues.

        Parameters
        ----------
        journal : str or Mapping, optional
            Target journal or page preset name (e.g. ``"nature"``, ``"science"``,
            ``"pnas"``, ``"cell"``, ``"ieee"``, ``"aps"``, ``"lancet"``, ``"nejm"``,
            ``"elsevier"``, ``"agu"``, ``"a4"``, ``"single_col"``, ``"double_col"``),
            or a custom specification dict with keys ``name``, ``col1_mm``, ``col2_mm``,
            and optional ``col15_mm``, ``max_height_mm``, ``min_font_pt``, ``min_dpi``.
        strict : bool, default False
            When True, warning-severity findings also cause ``report.ok`` to be False.
        cvd : bool, default True
            When True, checks series palettes under Protanopia, Deuteranopia, and
            Tritanopia and flags non-colorblind-safe rainbow colormaps.
        cvd_severity : float, default 1.0
            CVD simulation severity in ``[0.0, 1.0]``.
        min_font_pt : float, optional
            Minimum allowed font size in points (defaults to journal minimum or ``5.0`` pt).
        min_contrast : float, default 3.0
            Minimum WCAG 2.1 contrast ratio for text elements.
        min_series_contrast : float, default 1.5
            Minimum WCAG 2.1 contrast ratio for data series against the axes background.
        min_cvd_delta_e : float, default 12.0
            Minimum CIEDE2000 delta-E between distinct categorical series colors under CVD.

        Returns
        -------
        CheckReport
            Structured QA report with ``.ok``, ``.strict``, ``.score`` (0-100),
            ``.issues``, ``.findings``, ``.errors``, ``.warnings``, ``.to_dict()``,
            and ``.to_json()``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 5.0, 100)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.exp(-0.5 * x), color="#2563eb", label="Model")
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Response ($R$)")
        >>> report = fig.check(journal="nature", strict=False)
        >>> assert 0.0 <= report.score <= 100.0
        """
        from .cvd import CheckReport

        journal_name: str | None = None
        journal_spec_json: str | None = None
        if isinstance(journal, Mapping):
            journal_spec_json = json.dumps(dict(journal))
        elif journal is not None and not isinstance(journal, str):
            raise TypeError(
                f"journal must be a str, mapping, or None, got {type(journal).__name__}"
            )
        else:
            journal_name = journal
        if not isinstance(strict, bool):
            raise TypeError(f"strict must be a bool, got {type(strict).__name__}")
        if isinstance(cvd, bool) is False:
            raise TypeError(f"cvd must be a bool, got {type(cvd).__name__}")
        if isinstance(cvd_severity, bool) or not isinstance(cvd_severity, (int, float)):
            raise TypeError(
                f"cvd_severity must be a float in [0.0, 1.0], got {cvd_severity!r}"
            )
        if min_font_pt is not None and (
            isinstance(min_font_pt, bool) or not isinstance(min_font_pt, (int, float))
        ):
            raise TypeError(f"min_font_pt must be a float, got {min_font_pt!r}")
        if isinstance(min_contrast, bool) or not isinstance(min_contrast, (int, float)):
            raise TypeError(f"min_contrast must be a float, got {min_contrast!r}")
        if isinstance(min_series_contrast, bool) or not isinstance(
            min_series_contrast, (int, float)
        ):
            raise TypeError(
                f"min_series_contrast must be a float, got {min_series_contrast!r}"
            )
        if isinstance(min_cvd_delta_e, bool) or not isinstance(
            min_cvd_delta_e, (int, float)
        ):
            raise TypeError(f"min_cvd_delta_e must be a float, got {min_cvd_delta_e!r}")

        snap = self._snapshot_flushed_handle()
        payload = snap.check_json(
            journal=journal_name,
            strict=strict,
            cvd=cvd,
            cvd_severity=float(cvd_severity),
            min_font_pt=float(min_font_pt) if min_font_pt is not None else None,
            min_contrast=float(min_contrast),
            min_series_contrast=float(min_series_contrast),
            min_cvd_delta_e=float(min_cvd_delta_e),
            journal_spec_json=journal_spec_json,
        )
        return CheckReport.from_json(payload)

    def simulate_cvd(
        self,
        kind: str = "deuteranopia",
        *,
        severity: float = 1.0,
        dpi: float = 150.0,
        save: str | os.PathLike[str] | None = None,
    ) -> bytes:
        """Render this figure under physiologically accurate CVD simulation as PNG bytes.

        Does not mutate the live figure or flush pending guide queues.

        Parameters
        ----------
        kind : {"protanopia", "deuteranopia", "tritanopia", "achromatopsia"}, default "deuteranopia"
            CVD type (also accepts ``"protan"``, ``"deutan"``, ``"tritan"``, ``"grayscale"``).
        severity : float, default 1.0
            Deficiency severity in ``[0.0, 1.0]``.
        dpi : float, default 150.0
            Output raster resolution in dots per inch.
        save : str or PathLike, optional
            When given, writes the simulated PNG bytes to this file path.

        Returns
        -------
        bytes
            PNG-encoded simulated figure image.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 6.0, 100)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x), color="#dc2626", label="Control")
        >>> ax.plot(x, np.cos(x), color="#16a34a", label="Treatment")
        >>> png = fig.simulate_cvd("deuteranopia", severity=1.0, dpi=96)
        >>> assert png[1:4] == b"PNG"
        """
        from ._plotato import canonical_cvd_name_py

        if not isinstance(kind, str):
            raise TypeError(f"kind must be a str, got {type(kind).__name__}")
        canonical_cvd_name_py(kind)
        if isinstance(severity, bool) or not isinstance(severity, (int, float)):
            raise TypeError(f"severity must be a float, got {severity!r}")
        sev = float(severity)
        if not math.isfinite(sev) or sev < 0.0 or sev > 1.0:
            raise ValueError(
                f"severity must be finite and in [0.0, 1.0], got {severity!r}"
            )
        if isinstance(dpi, bool) or not isinstance(dpi, (int, float)):
            raise TypeError(f"dpi must be a float, got {dpi!r}")
        eff_dpi = float(dpi)
        if not math.isfinite(eff_dpi) or eff_dpi <= 0.0:
            raise ValueError(f"dpi must be finite and > 0.0, got {dpi!r}")

        snap = self._snapshot_flushed_handle()
        png_bytes = snap.to_cvd_png(kind=kind, severity=sev, dpi=eff_dpi)
        if save is not None:
            path = Path(os.fspath(save))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(png_bytes)
        return png_bytes

    def cvd_preview(
        self,
        *,
        severity: float = 1.0,
        dpi: float = 120.0,
    ) -> Figure:
        """Compose a 2x2 CVD comparison plate (Normal, Protanopia, Deuteranopia, Tritanopia).

        Renders this figure once in pure Rust, transforms pixels in-place for each
        dichromacy mode, and returns a new 2x2 :class:`Figure` ready for display or saving.
        Does not mutate the live figure or flush pending guide queues.

        Parameters
        ----------
        severity : float, default 1.0
            Deficiency severity in ``[0.0, 1.0]``.
        dpi : float, default 120.0
            Raster resolution used for each comparison panel.

        Returns
        -------
        Figure
            A 2x2 comparison figure showing Normal Vision, Protanopia, Deuteranopia,
            and Tritanopia side by side.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 6.0, 100)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x), color="#2563eb", label="Run A")
        >>> ax.plot(x, np.cos(x), color="#ea580c", label="Run B")
        >>> preview = fig.cvd_preview(dpi=72)
        >>> assert len(preview.axes) == 4
        """
        if isinstance(severity, bool) or not isinstance(severity, (int, float)):
            raise TypeError(f"severity must be a float, got {severity!r}")
        sev = float(severity)
        if not math.isfinite(sev) or sev < 0.0 or sev > 1.0:
            raise ValueError(
                f"severity must be finite and in [0.0, 1.0], got {severity!r}"
            )
        if isinstance(dpi, bool) or not isinstance(dpi, (int, float)):
            raise TypeError(f"dpi must be a float, got {dpi!r}")
        eff_dpi = float(dpi)
        if not math.isfinite(eff_dpi) or eff_dpi <= 0.0:
            raise ValueError(f"dpi must be finite and > 0.0, got {dpi!r}")

        snap = self._snapshot_flushed_handle()
        handle = snap.cvd_preview(severity=sev, dpi=eff_dpi)
        axes_list = [Axes(None, handle, idx, is_3d=False) for idx in range(4)]
        from .figure import Figure

        fig = Figure(handle, nrows=2, ncols=2, axes_list=axes_list)
        for ax in fig._axes:
            ax._figure = fig
        return fig

    def _reconstruct_figure_roles_from_spec(
        self, parsed: dict[str, Any] | None = None
    ) -> dict[int, Axes]:
        """Reconstruct internal backing canvas flags, positioned `add_axes`, and
        full-figure artist overlay wrappers from the authoritative native spec."""
        if parsed is None:
            parsed = json.loads(self._handle.spec_meta_json())
        assert parsed is not None
        axes_specs = parsed.get("axes") or []
        reconstructed: dict[int, Axes] = {}

        def _is_3d_spec(ax_spec: dict[str, object]) -> bool:
            proj = ax_spec.get("projection", "Cartesian2D")
            return isinstance(proj, dict) and ("ThreeD" in proj or "Globe3D" in proj)

        def _is_full_plate_bounds(bounds: object) -> bool:
            return (
                isinstance(bounds, (list, tuple))
                and len(bounds) == 4
                and all(
                    abs(float(a) - b) < 1e-6
                    for a, b in zip(bounds, (0.0, 0.0, 1.0, 1.0))
                )
            )

        existing_insets: dict[int, Axes] = {}
        for host_ax in self._axes:
            for ins in getattr(host_ax, "_insets", ()):
                existing_insets[int(ins._id)] = ins

        def _walk_insets(parent_ax: Axes, parent_spec: dict[str, Any]) -> None:
            for ins_spec in parent_spec.get("insets") or ():
                if not isinstance(ins_spec, dict):
                    continue
                ins_ax_spec = ins_spec.get("axes")
                if not isinstance(ins_ax_spec, dict) or "id" not in ins_ax_spec:
                    continue
                ins_id = int(ins_ax_spec["id"])
                bounds_in_fig = bool(ins_spec.get("bounds_in_figure", False))
                is_artist_ov = bool(ins_spec.get("is_figure_artist_overlay", False))
                is_pos_ax = bool(ins_spec.get("is_positioned_axes", False))
                if not bounds_in_fig and not is_artist_ov and not is_pos_ax:
                    continue
                ins_ax = existing_insets.get(ins_id)
                if ins_ax is None:
                    ins_ax = Axes(
                        cast("Figure", self),
                        self._handle,
                        ins_id,
                        is_3d=_is_3d_spec(ins_ax_spec),
                        _sync_rc=False,
                    )
                    ins_ax._is_inset = True
                    ins_ax._bounds_in_figure = bounds_in_fig
                    parent_ax._insets.append(ins_ax)
                    existing_insets[ins_id] = ins_ax
                reconstructed[ins_id] = ins_ax
                if is_artist_ov and _is_full_plate_bounds(ins_spec.get("bounds_frac")):
                    ins_ax._is_figure_overlay = True
                    self._figure_patch_axes = ins_ax
                elif is_pos_ax:
                    if not any(int(a._id) == ins_id for a in self._added_axes):
                        self._added_axes.append(ins_ax)
                _walk_insets(ins_ax, ins_ax_spec)

        for host_ax, ax_spec in zip(self._axes, axes_specs):
            cfg = ax_spec.get("config") or {}
            if bool(cfg.get("internal_backing_canvas", False)):
                host_ax._is_internal_backing_canvas = True
            _walk_insets(host_ax, ax_spec)

        # Preserve monotonic creation order in public `fig.axes` regardless of host reparenting.
        self._added_axes.sort(key=lambda a: int(a._id))

        if len(axes_specs) == 1 and len(self._axes) == 1:
            if getattr(self._axes[0], "_is_internal_backing_canvas", False):
                self._implicit_canvas_ax = self._axes[0]
                self._implicit_canvas_hidden = True

        self._sync_from_native_spec(parsed)
        return reconstructed

    @classmethod
    def _from_handle(cls, handle: FigureHandle) -> Figure:
        """Wrap a native Rust `FigureHandle` into a live Python `Figure` using metadata-only JSON."""
        parsed = json.loads(handle.spec_meta_json())
        grid = parsed.get("grid", {})
        nrows = int(grid.get("nrows", 1))
        ncols = int(grid.get("ncols", 1))
        axes_specs = parsed.get("axes", [])

        def _is_3d_spec(ax_spec: dict[str, object]) -> bool:
            proj = ax_spec.get("projection", "Cartesian2D")
            return isinstance(proj, dict) and ("ThreeD" in proj or "Globe3D" in proj)

        axes_list = []
        for ax_spec in axes_specs:
            ax_id = int(ax_spec["id"])
            axes_list.append(
                Axes(None, handle, ax_id, is_3d=_is_3d_spec(ax_spec), _sync_rc=False)
            )
        fig = cast(Any, cls)(handle, nrows=nrows, ncols=ncols, axes_list=axes_list)
        if "text_mode" in parsed:
            fig._text_mode_explicit = True
        if "typst_preamble" in parsed:
            fig._typst_preamble_explicit = True
        for ax in fig._axes:
            ax._figure = fig
            fig._live_axes_wrappers.add(ax)

        fig._reconstruct_figure_roles_from_spec(parsed)
        return cast("Figure", fig)

    @classmethod
    def from_json(cls, json_str: str) -> Figure:
        """Deserialize a :class:`Figure` from a JSON ``FigureSpec`` string.

        Parameters
        ----------
        json_str : str
            JSON string serialized by :meth:`to_json` or :meth:`to_spec_json`.

        Returns
        -------
        Figure
            Reconstructed ``Figure`` instance with live subplot wrappers.
        """
        handle = FigureHandle.from_json(json_str)
        fig = cls._from_handle(handle)
        if '"text_mode"' in json_str:
            fig._text_mode_explicit = True
        if '"typst_preamble"' in json_str:
            fig._typst_preamble_explicit = True
        return fig
