"""Widget, spec JSON serialization, schema, patching, and layout methods for Plotato Figure."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING, cast

from ._typing import ArrayLike
from .axes import Axes

if TYPE_CHECKING:
    from .figure import Figure


if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


class _FigureExportSpecMixin(_MixinBase):
    """Widget, spec JSON serialization, schema, patching, and layout methods for Plotato Figure."""

    def to_widget(
        self,
        *,
        width: int | float | str | None = None,
        height: int | float | str | None = None,
        dpi: float = 144,
        interactive: bool = True,
        linked_brush: bool = False,
        facecolor: str | None = None,
    ) -> object:
        """Wrap this figure in a bidirectional Jupyter `PlotatoWidget` (`anywidget`).

        Requires `anywidget` and `traitlets` (`pip install anywidget`). Supports
        live callbacks (`on_select`, `on_selection`, `on_zoom`, `on_click`,
        `on_camera_change`), in-place re-rendering via `widget.update(fig)`,
        and atomic incremental updates via `widget.patch_spec(patch)` /
        `widget.update_series(...)`. With ``facecolor=None`` (default) the widget
        uses the adaptive host theme of :meth:`to_embed_html` (transparent outer
        background, light/dark-aware chrome and toolbar); pass a color such as
        ``"white"`` to force an opaque stage.

        Parameters
        ----------
        width : int, float, or str, optional
            CSS width of the widget frame (numeric values are interpreted in pixels).
        height : int, float, or str, optional
            CSS height of the widget frame (numeric values are interpreted in pixels).
        dpi : float, default 144
            Raster resolution for the static (``interactive=False``) PNG fallback.
        interactive : bool, default True
            Render the interactive HTML embed instead of a static PNG.
        linked_brush : bool, default False
            Enable linked cross-panel brushing by default.
        facecolor : str or color, optional
            Embed stage background override. ``None`` (default) uses the adaptive
            host theme; e.g. ``"white"`` forces an opaque stage.

        Returns
        -------
        PlotatoWidget
            Interactive Jupyter ``anywidget`` instance synchronized with this figure.
        """
        from .widget import PlotatoWidget

        return PlotatoWidget(
            cast("Figure", self),
            width=width,
            height=height,
            dpi=dpi,
            interactive=interactive,
            linked_brush=linked_brush,
            facecolor=facecolor,
        )

    @property
    def schema_version(self) -> int:
        """Return the ``FigureSpec`` integer JSON schema version for this figure."""
        return int(self._handle.schema_version)

    @property
    def spec_version(self) -> str:
        """Return the semantic ``FigureSpec`` version string (``"1.0"``)."""
        return str(self._handle.spec_version)

    def to_json(self) -> str:
        """Serialize the figure specification to JSON.

        Returns
        -------
        str
            Canonical JSON string representing the complete ``FigureSpec``.
        """
        self._flush_guide_queue()
        return self._handle.to_json()

    @classmethod
    def from_spec_json(cls, json_str: str) -> Figure:
        """Deserialize and validate a :class:`Figure` from a ``FigureSpec`` 1.0 JSON string.

        Parameters
        ----------
        json_str : str
            JSON string serialized by :meth:`to_json`.

        Returns
        -------
        Figure
            Reconstructed live ``Figure`` instance.
        """
        return cls.from_json(json_str)

    @staticmethod
    def spec_schema() -> dict[str, object]:
        """Return the JSON Schema (Draft 2020-12) document for ``FigureSpec`` 1.0.

        Returns
        -------
        dict of str to Any
            Parsed JSON Schema mapping describing all valid ``FigureSpec`` fields.
        """
        from .cvd import figure_spec_schema

        return figure_spec_schema()

    def apply_patch(
        self,
        patch: str | Sequence[Mapping[str, object]],
    ) -> Figure:
        """Atomically apply an RFC 6902 JSON Patch in place to this figure.

        Every patch operation (``add``, ``remove``, ``replace``, ``move``, ``copy``,
        ``test``) is validated on a detached snapshot (including deferred guide
        flushing, ``FigureSpec`` schema/invariants, and live ``Axes`` ID
        preservation across main axes, twins, panels, and insets) before mutating
        the live figure or flushing queued guides. On any failure, the figure and
        its guide queue are left completely untouched and ``ValueError`` is raised.

        Parameters
        ----------
        patch : str or list of dict
            RFC 6902 JSON Patch array as a JSON string or Python sequence of op dicts.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        if isinstance(patch, str):
            patch_json = patch
        elif isinstance(patch, Sequence) and not isinstance(patch, (bytes, bytearray)):
            patch_json = json.dumps(list(patch))
        else:
            raise TypeError(
                f"patch must be a JSON string or sequence of op dicts, got {type(patch).__name__}"
            )

        # Dry-run on a detached flushed snapshot before mutating _guide_queue or _handle.
        before_ids = set(self._handle.all_axes_ids())
        snapshot = self._snapshot_flushed_handle()
        snapshot.apply_patch(patch_json)

        after_ids = set(snapshot.all_axes_ids())
        if not before_ids.issubset(after_ids):
            missing_ids = sorted(before_ids - after_ids)
            raise ValueError(
                f"apply_patch cannot remove or renumber live Axes IDs {missing_ids}; "
                "use Figure.from_json() to construct a figure with a different axes topology"
            )

        # Dry-run passed: commit atomically to the live figure.
        self._flush_guide_queue()
        self._handle.apply_patch(patch_json)
        self._sync_from_native_spec()
        return cast("Figure", self)

    def _sync_from_native_spec(
        self,
        parsed: dict[str, Any] | None = None,
        *,
        axes_state_override: dict[int, dict[str, bool]] | None = None,
    ) -> None:
        """Reconcile Python Axes wrapper state from the authoritative native JSON spec."""
        if parsed is None:
            try:
                parsed = json.loads(self._handle.spec_meta_json())
            except (
                AttributeError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                _LOGGER.debug(
                    "Failed to read spec_meta_json for figure inspection: %s", exc
                )
                return
        if not isinstance(parsed, dict):
            return

        spec_by_id = {}

        def _collect_specs(ax_spec: dict[str, Any]) -> None:
            if not isinstance(ax_spec, dict) or "id" not in ax_spec:
                return
            spec_by_id[int(ax_spec["id"])] = ax_spec
            for k in ("twin_x", "twin_y"):
                sub = ax_spec.get(k)
                if isinstance(sub, dict):
                    _collect_specs(sub)
            for sub in ax_spec.get("extra_twins") or ():
                if isinstance(sub, dict):
                    _collect_specs(sub)
            for p in ax_spec.get("panels") or ():
                if isinstance(p, dict) and isinstance(p.get("axes"), dict):
                    _collect_specs(p["axes"])
            for ins in ax_spec.get("insets") or ():
                if isinstance(ins, dict) and isinstance(ins.get("axes"), dict):
                    _collect_specs(ins["axes"])

        for ax_spec in parsed.get("axes") or ():
            _collect_specs(ax_spec)

        ab_map = {"below": True, "line": "line", "above": False}
        title_keys = (
            "title",
            "ltitle",
            "rtitle",
            "ultitle",
            "uctitle",
            "urtitle",
            "lltitle",
            "lctitle",
            "lrtitle",
        )

        def _sync_wrapper(ax_obj: Axes) -> None:
            ax_spec = spec_by_id.get(int(ax_obj._id))
            if ax_spec is None:
                return
            cfg = ax_spec.get("config") or {}
            ax_obj._axis_on = bool(cfg.get("axis_on", True))
            ax_obj._frame_on = bool(cfg.get("frame_on", True))
            raw_ab = cfg.get("axisbelow", "below")
            mapped_ab = ab_map.get(str(raw_ab).strip().lower(), True)
            ax_obj._axisbelow = mapped_ab
            ax_obj._format_meta["axisbelow"] = mapped_ab

            for tk in title_keys:
                val = cfg.get(tk)
                if val is not None:
                    ax_obj._format_meta[tk] = str(val)
                else:
                    ax_obj._format_meta.pop(tk, None)
            if "title_align" in cfg and cfg["title_align"] is not None:
                ax_obj._format_meta["title_align"] = str(cfg["title_align"]).lower()
            else:
                ax_obj._format_meta.pop("title_align", None)

            for lbl_key in ("xlabel", "ylabel"):
                lbl_val = cfg.get(lbl_key)
                if lbl_val is not None:
                    ax_obj._format_meta[lbl_key] = str(lbl_val)
                else:
                    ax_obj._format_meta.pop(lbl_key, None)

            raw_xlim = cfg.get("xlim")
            if isinstance(raw_xlim, (list, tuple)) and len(raw_xlim) == 2:
                ax_obj._format_meta["xlim"] = (float(raw_xlim[0]), float(raw_xlim[1]))
                ax_obj._user_xlim = True
            else:
                ax_obj._format_meta.pop("xlim", None)
                ax_obj._user_xlim = False

            raw_ylim = cfg.get("ylim")
            if isinstance(raw_ylim, (list, tuple)) and len(raw_ylim) == 2:
                ax_obj._format_meta["ylim"] = (float(raw_ylim[0]), float(raw_ylim[1]))
                ax_obj._user_ylim = True
            else:
                ax_obj._format_meta.pop("ylim", None)
                ax_obj._user_ylim = False

            inv_x = bool(cfg.get("invert_x", False))
            inv_y = bool(cfg.get("invert_y", False))
            ov = (
                axes_state_override.get(int(ax_obj._id))
                if axes_state_override is not None
                else None
            )
            if ov is not None:
                ax_obj._invert_x = bool(ov.get("_invert_x", inv_x))
                ax_obj._invert_y = bool(ov.get("_invert_y", inv_y))
                ax_obj._auto_inverted_x = bool(ov.get("_auto_inverted_x", False))
                ax_obj._auto_inverted_y = bool(ov.get("_auto_inverted_y", False))
                ax_obj._user_invert_x = bool(ov.get("_user_invert_x", False))
                ax_obj._user_invert_y = bool(ov.get("_user_invert_y", False))
                ax_obj._user_xlim = bool(ov.get("_user_xlim", raw_xlim is not None))
                ax_obj._user_ylim = bool(ov.get("_user_ylim", raw_ylim is not None))
                ax_obj._seen_non_decreasing_x = bool(
                    ov.get("_seen_non_decreasing_x", False)
                )
                ax_obj._seen_non_decreasing_y = bool(
                    ov.get("_seen_non_decreasing_y", False)
                )
            else:
                ax_obj._invert_x = inv_x
                if not inv_x:
                    ax_obj._auto_inverted_x = False
                    ax_obj._user_invert_x = False
                elif not (ax_obj._auto_inverted_x and not ax_obj._user_invert_x):
                    ax_obj._user_invert_x = True

                ax_obj._invert_y = inv_y
                if not inv_y:
                    ax_obj._auto_inverted_y = False
                    ax_obj._user_invert_y = False
                elif not (ax_obj._auto_inverted_y and not ax_obj._user_invert_y):
                    ax_obj._user_invert_y = True

            if "facecolor" in cfg:
                ax_obj._facecolor = cfg["facecolor"]
            if ax_obj._spines_proxy is not None and isinstance(cfg.get("spines"), dict):
                sp_cfg = cfg["spines"]
                for side, proxy in ax_obj._spines_proxy.items():
                    if side in sp_cfg:
                        proxy._visible = bool(sp_cfg[side])

        seen: set[int] = set()
        candidates: list[Axes] = []
        for group in (
            getattr(self, "_axes", ()),
            getattr(self, "_added_axes", ()),
            getattr(self, "_live_axes_wrappers", ()),
        ):
            for a in group:
                if isinstance(a, Axes) and id(a) not in seen:
                    seen.add(id(a))
                    candidates.append(a)
        if getattr(self, "_figure_patch_axes", None) is not None:
            fp_ax = self._figure_patch_axes
            if isinstance(fp_ax, Axes) and id(fp_ax) not in seen:
                seen.add(id(fp_ax))
                candidates.append(fp_ax)
        for a in candidates:
            _sync_wrapper(a)

    def update_series(
        self,
        axes_idx: int | Axes,
        series_idx: int,
        *,
        x: ArrayLike | None = None,
        y: ArrayLike | None = None,
        z: ArrayLike | None = None,
    ) -> Figure:
        """Update series data arrays in place in Rust with zero JSON round-trips.

        Designed for ultra-low-latency 60 FPS interactive slider and streaming
        callbacks. Validates ownership, finite numeric inputs, and matching array
        lengths atomically before mutating.

        Parameters
        ----------
        axes_idx : int or Axes
            Target subplot index (0-based flat index, explicit axes ID, or ``Axes`` instance
            belonging to this figure).
        series_idx : int
            0-based index of the series on the target axes.
        x : array-like, optional
            Replacement 1D finite numeric x-coordinate array.
        y : array-like, optional
            Replacement 1D finite numeric y-coordinate array.
        z : array-like, optional
            Replacement 1D (3D scatter/line) or 2D (image/surface/contour) finite
            numeric z-value array.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        if isinstance(axes_idx, Axes):
            if getattr(axes_idx, "_figure", None) is not self:
                raise ValueError(
                    "Axes passed to Figure.update_series does not belong to this Figure"
                )
            resolved_ax_id = int(axes_idx._id)
        else:
            if isinstance(axes_idx, bool):
                raise TypeError("axes_idx must be an int or Axes, not bool")
            idx_int = int(axes_idx)
            if idx_int < 0:
                raise ValueError(f"axes_idx must be non-negative, got {idx_int}")
            if idx_int < len(self._axes):
                resolved_ax_id = int(self._axes[idx_int]._id)
            else:
                resolved_ax_id = idx_int
        if isinstance(series_idx, bool):
            raise TypeError("series_idx must be an int, not bool")
        s_idx = int(series_idx)
        if s_idx < 0:
            raise IndexError(f"series_idx must be non-negative, got {s_idx}")
        self._handle.patch_series_data(
            resolved_ax_id,
            s_idx,
            x=x,
            y=y,
            z=z,
        )
        return cast("Figure", self)

    def _restore_spec_json(
        self,
        spec_json: str,
        *,
        axes_state_override: dict[int, dict[str, bool]] | None = None,
    ) -> None:
        """Restore the native figure specification from ``spec_json`` and sync Python wrappers."""
        self._handle.restore_from_json(spec_json)
        self._sync_from_native_spec(axes_state_override=axes_state_override)

    def layout_json(self) -> str:
        """Solve and serialize the figure layout geometry to JSON.

        Returns
        -------
        str
            JSON string containing solved figure dimensions, subplot bounding boxes,
            and guide geometry in points.
        """
        self._flush_guide_queue()
        return self._handle.layout_json()
