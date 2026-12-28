"""File save, guide snapshot/restore, and payload methods for Plotato Figure."""

from __future__ import annotations

import logging

import io
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any
from ._typing import ColorLike, ColorSequence
from ._figure_helpers import _normalize_figure_facecolor
from ._typing import BackendName

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


class _FigureExportSaveMixin(_MixinBase):
    """File save, guide snapshot/restore, and payload methods for Plotato Figure."""

    def save(
        self,
        path: str | os.PathLike[str] | Any,
        dpi: float | None = None,
        backend: BackendName | str | None = None,
        format: str | None = None,
        *,
        facecolor: ColorLike | ColorSequence | None = None,
        edgecolor: ColorLike | ColorSequence | None = None,
        transparent: bool | None = None,
        bbox_inches: object = None,
        pad_inches: float | None = None,
        compress: bool = True,
        compression: str = "lzw",
        alpha: bool | None = None,
        **extra_kwargs: object,
    ) -> Path | None:
        """Save the figure to a file path or writable buffer (``BytesIO`` / ``StringIO``).

        Parameters
        ----------
        path : str, os.PathLike, or file-like
            Destination path (``.svg``, ``.pdf``, ``.png``, ``.tif``, ``.tiff``,
            ``.html``, ``.typ``, ``.json``) or writable file-like object.
        dpi : float, optional
            Raster resolution in dots per inch for PNG and TIFF output.
        backend : BackendName, optional
            Override rendering backend (``"wgpu"``, ``"cpu"``, ``"svg"``, ``"pdf"``, ``"typst"``, ``"html"``).
        format : str, optional
            Explicit output format when saving to a buffer or non-standard filename.
        facecolor : color or ``"auto"`` or ``"none"``, optional
            Temporary figure background color override for this export (accepts CSS/hex
            strings, RGB/RGBA tuples, ``"auto"``, or ``"none"``).
        edgecolor : color or None, optional
            Accepted for Matplotlib ``savefig`` compatibility (CSS/hex color or RGB/RGBA
            tuple); Plotato figures are borderless by default.
        transparent : bool, optional
            When ``True``, export with a transparent figure background.
        bbox_inches : {'tight'} or None, optional
            Pass ``"tight"`` to shrink outer margins to ``pad_inches`` on a detached
            export snapshot without mutating the figure.
        pad_inches : float, optional
            Outer padding in inches applied when ``bbox_inches="tight"`` (defaults to ``0.1``).
        compress : bool, default True
            When exporting to ``.pdf``, whether to Flate-compress PDF content streams.
        compression : {"lzw", "deflate", "none"}, default "lzw"
            Lossless compression method when exporting to ``.tif`` / ``.tiff``.
        alpha : bool, optional
            Explicitly include or strip the alpha channel when exporting to ``.tif`` / ``.tiff``.
        **extra_kwargs : Any
            Additional Matplotlib ``savefig`` keyword arguments accepted for compatibility.

        Returns
        -------
        Path or None
            Resolved output ``Path`` when writing to disk, or ``None`` for buffers.

        Examples
        --------
        >>> import io
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 6.0, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x), color="#2563eb")
        >>> buf = io.BytesIO()
        >>> fig.save(buf, format="png", dpi=96, backend="cpu")
        >>> assert buf.getvalue()[1:4] == b"PNG"
        """
        is_file_like = callable(getattr(path, "write", None)) and not isinstance(
            path, (str, bytes, os.PathLike)
        )
        fmt = format.strip().lower().lstrip(".") if format is not None else None

        if is_file_like:
            if fmt is None:
                buf_name = getattr(path, "name", None)
                if isinstance(buf_name, (str, os.PathLike)):
                    suffix = Path(buf_name).suffix.lower().lstrip(".")
                    if suffix:
                        fmt = suffix
            if fmt is None:
                fmt = "svg" if isinstance(path, io.TextIOBase) else "png"
            out: Path | None = None
        else:
            out = (
                Path(os.fspath(path))
                if not isinstance(path, bytes)
                else Path(path.decode())
            )
            if fmt is None:
                fmt = out.suffix.lower().lstrip(".")

        # Validate export format and overrides up front before touching handles or guide queues.
        if fmt not in (
            "svg",
            "pdf",
            "png",
            "tif",
            "tiff",
            "html",
            "htm",
            "typ",
            "typst",
            "json",
        ):
            label = (
                f"format {format!r}"
                if format is not None
                else f"extension {out.suffix if out is not None else ''!r}"
            )
            raise ValueError(
                f"Unsupported export {label}; expected .svg, .pdf, .png, .tif, .tiff, .html, .typ, or .json"
            )

        override_fc: str | None = None
        has_fc_override = False
        if transparent is True:
            override_fc = "none"
            has_fc_override = True
        elif facecolor is not None:
            if not (isinstance(facecolor, str) and facecolor.strip().lower() == "auto"):
                override_fc = _normalize_figure_facecolor(facecolor)
                has_fc_override = True

        is_tight_bbox = (
            isinstance(bbox_inches, str) and bbox_inches.strip().lower() == "tight"
        )
        pad_pt = (
            max(0.0, (0.1 if pad_inches is None else float(pad_inches)) * 72.0)
            if is_tight_bbox
            else 0.0
        )

        if out is not None and not out.parent.is_dir():
            import errno

            # Fail before flushing deferred guides so a bad path never consumes them.
            raise FileNotFoundError(
                errno.ENOENT, "No such file or directory", str(out.parent)
            )
        # Roll back a live deferred-guide flush if the export or the write fails.
        rollback: tuple[object, ...] | None = None
        if (self._guide_queue or self._pending_1d_colorbars) and not (
            is_tight_bbox or has_fc_override
        ):
            rollback = self._capture_live_guide_state()
        try:
            return self._save_payload(
                path,
                out,
                fmt,
                is_file_like=is_file_like,
                is_tight_bbox=is_tight_bbox,
                has_fc_override=has_fc_override,
                override_fc=override_fc,
                pad_pt=pad_pt,
                backend=backend,
                dpi=dpi,
                compress=compress,
                compression=compression,
                alpha=alpha,
            )
        except BaseException:
            if rollback is not None:
                self._restore_live_guide_state(rollback)
            raise

    savefig = save

    def _capture_live_guide_state(self) -> tuple[object, ...]:
        """Capture everything a live deferred-guide flush mutates, for `save()` rollback:
        the native spec, both queues (same slot objects), colorbar proxy bindings, legend
        ref bindings, and per-owner cached legend state."""
        slots = list(self._guide_queue.values()) + list(
            self._pending_1d_colorbars.values()
        )
        proxies = [
            (p, p.__dict__.get("_cb_id"), p.__dict__.get("_slot_ref"))
            for s in slots
            for p in s.get("proxies", ())
        ]
        refs = [
            (r, r.legend_id) for r in getattr(self, "_queued_legend_refs", None) or ()
        ]
        owners = [self, *self._iter_all_axes_for_guides()]
        owner_state = [
            (
                o,
                getattr(o, "_last_legend_entries", None),
                getattr(o, "_last_legend_ref", None),
            )
            for o in owners
        ]

        def _snap(obj: object, depth: int = 0) -> object:
            # In-place restorable snapshot of nested slot containers (same objects).
            if depth > 6:
                return None
            if isinstance(obj, dict):
                return (obj, [(k, v, _snap(v, depth + 1)) for k, v in obj.items()])
            if isinstance(obj, list):
                return (obj, [(v, _snap(v, depth + 1)) for v in obj])
            return None

        return (
            self._handle.clone_handle(),
            dict(self._guide_queue),
            dict(self._pending_1d_colorbars),
            [_snap(s) for s in slots],
            proxies,
            refs,
            owner_state,
            self.stale,
            dict(getattr(self, "_legend_seq_by_id", None) or {}),
            getattr(self, "_legend_seq", 0),
        )

    def _restore_live_guide_state(self, saved: tuple[Any, ...]) -> None:
        (
            pre_handle,
            pre_queue,
            pre_pending,
            slot_snaps,
            proxies,
            refs,
            owner_state,
            stale,
            seq_map,
            seq,
        ) = saved

        def _unsnap(snap: Any) -> None:
            if snap is None:
                return
            obj, items = snap
            if isinstance(obj, dict):
                obj.clear()
                for k, v, sub in items:
                    obj[k] = v
                    _unsnap(sub)
            else:
                obj[:] = [v for v, _ in items]
                for _, sub in items:
                    _unsnap(sub)

        # Spec AND every native id counter / retired-id set, in place (handle identity kept),
        # so an identical retry never advances legend, entry or colorbar ids.
        self._handle.restore_from_handle(pre_handle)
        self._legend_seq_by_id = seq_map
        self._legend_seq = seq
        for snap in slot_snaps:
            _unsnap(snap)
        self._guide_queue.clear()
        self._guide_queue.update(pre_queue)
        self._pending_1d_colorbars.clear()
        self._pending_1d_colorbars.update(pre_pending)
        for p, cb_id, slot_ref in proxies:
            p._cb_id = cb_id
            p._slot_ref = slot_ref
        for r, legend_id in refs:
            r.legend_id = legend_id
        for o, ents, ref in owner_state:
            try:
                o._last_legend_entries = ents
                o._last_legend_ref = ref
            except (AttributeError, TypeError) as _exc:
                _LOGGER.debug(
                    "_figure_export_save._restore_live_guide_state: suppressed %s: %s",
                    type(_exc).__name__,
                    _exc,
                )
        self.stale = stale

    def _iter_all_axes_for_guides(self) -> list[object]:
        out: list[object] = []
        seen: set[int] = set()
        stack = list(self._axes)
        while stack:
            ax = stack.pop(0)
            if ax is None or id(ax) in seen:
                continue
            seen.add(id(ax))
            out.append(ax)
            pdict = getattr(ax, "_panel_dict", None)
            if isinstance(pdict, dict):
                for plist in pdict.values():
                    stack.extend(plist)
            for attr in ("_insets", "_panels", "_twins", "_twin_axes", "_extra_twins"):
                kids = getattr(ax, attr, None)
                if isinstance(kids, (list, tuple)):
                    stack.extend(kids)
        return out

    def _save_payload(
        self,
        path: Any,
        out: Path | None,
        fmt: str,
        *,
        is_file_like: bool,
        is_tight_bbox: bool,
        has_fc_override: bool,
        override_fc: str | None,
        pad_pt: float,
        backend: Any,
        dpi: Any,
        compress: bool,
        compression: str = "lzw",
        alpha: bool | None = None,
    ) -> Path | None:
        orig_handle: Any = None
        orig_guide_queue: Any = None
        orig_pending_1d: Any = None
        orig_fancy_axes: Any = None
        orig_custom_axes: Any = None
        has_fancy_attr = False
        has_custom_attr = False
        if is_tight_bbox or has_fc_override:
            tmp_handle = self._snapshot_flushed_handle()
            if is_tight_bbox:
                tmp_handle.set_grid_spacing(
                    left_pad_pt=pad_pt,
                    right_pad_pt=pad_pt,
                    top_pad_pt=pad_pt,
                    bottom_pad_pt=pad_pt,
                    outer_pad_pt=pad_pt,
                )
            if has_fc_override:
                tmp_handle.set_figure_facecolor_override(override_fc)
            orig_handle = self._handle
            orig_guide_queue = self._guide_queue
            orig_pending_1d = self._pending_1d_colorbars
            has_fancy_attr = hasattr(self, "_fancy_arrow_axes")
            if has_fancy_attr:
                orig_fancy_axes = self._fancy_arrow_axes
                self._fancy_arrow_axes = []
            has_custom_attr = hasattr(self, "_custom_arrow_axes")
            if has_custom_attr:
                orig_custom_axes = self._custom_arrow_axes
                self._custom_arrow_axes = []
            self._handle = tmp_handle
            self._guide_queue = {}
            self._pending_1d_colorbars = {}

        try:
            if fmt == "svg":
                payload: str | bytes = self.to_svg(backend=backend)
            elif fmt == "pdf":
                payload = self.to_pdf(backend=backend, compress=compress)
            elif fmt == "png":
                payload = self.to_png(dpi=dpi, backend=backend)
            elif fmt in ("tif", "tiff"):
                payload = self.to_tiff(
                    dpi=dpi,
                    compression=compression,
                    backend=backend,
                    alpha=alpha,
                )
            elif fmt in ("html", "htm"):
                payload = self.to_html()
            elif fmt in ("typ", "typst"):
                payload = self.to_typst()
            else:
                payload = self.to_json()
        finally:
            if orig_handle is not None:
                self._handle = orig_handle
                self._guide_queue = orig_guide_queue
                self._pending_1d_colorbars = orig_pending_1d
                if has_fancy_attr:
                    self._fancy_arrow_axes = orig_fancy_axes
                if has_custom_attr:
                    self._custom_arrow_axes = orig_custom_axes

        if is_file_like:
            if isinstance(payload, str):
                try:
                    path.write(payload)
                except TypeError:
                    path.write(payload.encode("utf-8"))
            else:
                path.write(payload)
            return None

        assert out is not None
        if isinstance(payload, str):
            out.write_text(payload, encoding="utf-8")
        else:
            out.write_bytes(payload)
        return out
