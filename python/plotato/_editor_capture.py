"""Opt-in callsite provenance capture and stable artist tracking for Plotato's live editor."""

from __future__ import annotations

import contextlib
import contextvars
import inspect
import itertools
import logging
import os
import weakref
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

_LOGGER = logging.getLogger("plotato")
_PLOTATO_PKG_DIR = Path(__file__).resolve().parent
_EDIT_MODE_DEPTH: contextvars.ContextVar[int] = contextvars.ContextVar(
    "_plotato_edit_mode_depth", default=0
)
_EDIT_MODE_DISABLED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_plotato_edit_mode_disabled", default=False
)
_EDIT_CALLSITE_REGISTRY: contextvars.ContextVar[
    dict[tuple[str, int, int | None, str, str], set[tuple[int, str]]] | None
] = contextvars.ContextVar("_plotato_edit_callsite_registry", default=None)
_ENV_CALLSITE_REGISTRY: dict[
    tuple[str, int, int | None, str, str], dict[int, tuple[Any, str]]
] = {}
_FIG_UID_SEQ = itertools.count(1)
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
_SINGLETON_KINDS = frozenset({"title", "xlabel", "ylabel", "xlim", "ylim", "suptitle"})
_ENV_GET = os.environ.get


def is_edit_mode_active(fig: object | None = None) -> bool:
    """Return ``True`` when opt-in edit callsite capture is active.

    Performs a lightweight context-variable and ``PLOTATO_EDIT`` environment
    check; tracking containers on :class:`~plotato.Figure` are allocated lazily
    only when capture actually fires.

    Parameters
    ----------
    fig : Figure, optional
        Optional figure instance whose per-figure ``_edit_capture_enabled`` flag
        is also checked.

    Returns
    -------
    bool
        ``True`` if ``with plotato.edit_mode():``, ``PLOTATO_EDIT=1``, or
        per-figure capture is enabled (and not suspended via ``edit_mode(False)``);
        ``False`` otherwise.
    """
    if _EDIT_MODE_DISABLED.get():
        return False
    if _EDIT_MODE_DEPTH.get() > 0:
        return True
    env_val = _ENV_GET("PLOTATO_EDIT")
    if env_val is not None and env_val.strip().lower() in _TRUTHY_ENV:
        return True
    if fig is not None and getattr(fig, "_edit_capture_enabled", False):
        return True
    return False


@contextlib.contextmanager
def edit_mode(enabled: bool = True) -> Iterator[None]:
    """Context manager enabling or suspending opt-in callsite capture for interactive editing.

    Thread-safe and async-safe via ``contextvars``; suspending capture with
    ``edit_mode(False)`` never mutates process-wide environment variables.

    Parameters
    ----------
    enabled : bool, default True
        When ``True``, record deterministic artist IDs and user-script callsite
        provenance for editable figure/axes calls inside the ``with`` block.
        When ``False``, temporarily suspend capture in the current execution
        context even if nested or if ``PLOTATO_EDIT=1`` is set.

    Yields
    ------
    None
        Control returns to the caller with the updated capture state active.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 6.0, 80)
    >>> with plt.edit_mode():
    ...     fig, ax = plt.subplots()
    ...     ax.plot(x, np.sin(x))
    ...     ax.set_title("Waveforms")
    >>> assert "ax0_title" in fig._tracked_artists
    """
    if enabled:
        prev_disabled = _EDIT_MODE_DISABLED.set(False)
        cur_depth = _EDIT_MODE_DEPTH.get()
        prev_depth = _EDIT_MODE_DEPTH.set(cur_depth + 1)
        prev_reg = (
            _EDIT_CALLSITE_REGISTRY.set({})
            if cur_depth == 0 or _EDIT_CALLSITE_REGISTRY.get() is None
            else None
        )
        try:
            yield
        finally:
            if prev_reg is not None:
                _EDIT_CALLSITE_REGISTRY.reset(prev_reg)
            _EDIT_MODE_DEPTH.reset(prev_depth)
            _EDIT_MODE_DISABLED.reset(prev_disabled)
    else:
        prev_disabled = _EDIT_MODE_DISABLED.set(True)
        try:
            yield
        finally:
            _EDIT_MODE_DISABLED.reset(prev_disabled)


@dataclass(frozen=True)
class CallsiteProvenance:
    """User-code callsite location captured for an editable Plotato artist.

    Attributes
    ----------
    file_path : str
        Normalized path to the user source file containing the call.
    lineno : int
        1-indexed starting line number of the call expression.
    col_offset : int or None
        0-indexed UTF-8 byte column offset on ``lineno`` matching Python's AST,
        or ``None`` when bytecode column tables are unavailable (e.g. Python 3.10
        or ``-X no_debug_ranges``).
    func_name : str
        Enclosing function or module name (``"<module>"`` at top level).
    end_lineno : int or None
        Optional 1-indexed ending line number of the call expression.
    end_col_offset : int or None
        Optional 0-indexed UTF-8 byte ending column offset of the call expression.
    """

    file_path: str
    lineno: int
    col_offset: int | None
    func_name: str
    end_lineno: int | None = None
    end_col_offset: int | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize callsite provenance to a JSON-compatible dictionary.

        Returns
        -------
        dict of str to object
            Dictionary containing file path, line/column offsets, and function name.
        """
        return {
            "file_path": self.file_path,
            "file_name": Path(self.file_path).name if self.file_path else "",
            "lineno": int(self.lineno),
            "col_offset": None if self.col_offset is None else int(self.col_offset),
            "end_lineno": self.end_lineno,
            "end_col_offset": self.end_col_offset,
            "func_name": self.func_name,
        }


@dataclass
class TrackedArtist:
    """Tracked editable artist attached to a :class:`plotato.Figure`.

    Attributes
    ----------
    artist_id : str
        Deterministic identifier (or explicit ``gid``) keyed across code and sidecar tweaks.
    kind : str
        Artist category (``"text"``, ``"annotate"``, ``"legend"``, ``"title"``,
        ``"xlabel"``, ``"ylabel"``, ``"xlim"``, ``"ylim"``, ``"patch"``, or ``"suptitle"``).
    axes_id : int or None
        Owning axes ID, or ``None`` for figure-level artists such as ``suptitle``.
    call_method : str
        Plotato method name invoked at the callsite (e.g. ``"text"``, ``"set_title"``, ``"format"``).
    provenance : CallsiteProvenance or None
        Captured user-script callsite, or ``None`` for synthesized artists.
    props : dict of str to Any
        Current editable property values (text, coordinates, fontsize, color, limits, loc).
    binding : dict of str to Any
        Native figure slot binding metadata used for live updates and safe sidecar replay.
    initial_props : dict of str to Any
        Snapshot of initial property values captured at creation time for call disambiguation.
    """

    artist_id: str
    kind: str
    axes_id: int | None
    call_method: str
    provenance: CallsiteProvenance | None
    props: dict[str, Any] = field(default_factory=dict)
    binding: dict[str, Any] = field(default_factory=dict)
    initial_props: dict[str, Any] = field(default_factory=dict)
    callsite_registry: dict[Any, Any] | None = field(
        default=None, repr=False, compare=False
    )
    ownership_key: tuple[str, int, int | None, str, str] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not self.initial_props and self.props:
            self.initial_props = dict(self.props)

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize public metadata for the interactive editor UI.

        Returns
        -------
        dict of str to Any
            JSON-safe dictionary without live Python object references.
        """
        return {
            "artist_id": self.artist_id,
            "kind": self.kind,
            "axes_id": self.axes_id,
            "call_method": self.call_method,
            "provenance": (
                self.provenance.to_dict() if self.provenance is not None else None
            ),
            "props": dict(self.props),
        }


def _is_internal_frame(filename: str) -> bool:
    """Return ``True`` if ``filename`` belongs to Plotato internals or frozen import machinery."""
    if not filename:
        return True
    if filename.startswith("<frozen ") or filename in (
        "<importlib>",
        "<string>",
        "<stdin>",
    ):
        return filename.startswith("<frozen ")
    try:
        resolved = Path(filename).resolve()
    except OSError:
        return False
    return resolved == _PLOTATO_PKG_DIR or _PLOTATO_PKG_DIR in resolved.parents


def _frame_call_position(
    frame: Any,
) -> tuple[int, int | None, int | None, int | None]:
    """Extract ``(lineno, col_offset, end_lineno, end_col_offset)`` from a Python frame."""
    lineno = int(frame.f_lineno)
    col_offset: int | None = None
    end_lineno: int | None = None
    end_col_offset: int | None = None
    co_positions = getattr(frame.f_code, "co_positions", None)
    if callable(co_positions):
        try:
            instr_idx = int(frame.f_lasti) // 2
            pos_iter = cast(
                Iterable[tuple[int | None, int | None, int | None, int | None]],
                co_positions(),
            )
            positions = list(pos_iter)
            if 0 <= instr_idx < len(positions):
                p_line, p_end_line, p_col, p_end_col = positions[instr_idx]
                if p_line is not None:
                    lineno = int(p_line)
                if p_col is not None:
                    col_offset = int(p_col)
                if p_end_line is not None:
                    end_lineno = int(p_end_line)
                if p_end_col is not None:
                    end_col_offset = int(p_end_col)
        except (IndexError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to read bytecode call position: %s", exc)
    return (lineno, col_offset, end_lineno, end_col_offset)


def _normalize_unlinked_path(raw_path: str) -> str:
    """Normalize a user file path without silently following a leaf symlink."""
    p = Path(raw_path)
    try:
        parent = p.parent.resolve()
        return str(parent / p.name)
    except OSError:
        return raw_path


def capture_callsite(
    *, skip_extra_files: frozenset[Path] = frozenset()
) -> CallsiteProvenance | None:
    """Capture the first user-code callsite outside internal ``plotato`` frames.

    Parameters
    ----------
    skip_extra_files : frozenset of Path, optional
        Additional resolved file paths to skip while walking the call stack.

    Returns
    -------
    CallsiteProvenance or None
        Normalized callsite provenance for the outermost user call, or ``None`` if
        no user source frame is present on the stack.
    """
    frame = inspect.currentframe()
    try:
        cur = frame.f_back if frame is not None else None
        while cur is not None:
            raw_file = str(cur.f_code.co_filename or "")
            if not _is_internal_frame(raw_file):
                is_pseudo = raw_file.startswith("<") and raw_file.endswith(">")
                norm_str = raw_file
                if not is_pseudo:
                    norm_str = _normalize_unlinked_path(raw_file)
                    try:
                        if Path(raw_file).resolve() in skip_extra_files:
                            cur = cur.f_back
                            continue
                    except OSError as exc:
                        _LOGGER.debug(
                            "Failed to resolve frame path %s: %s", raw_file, exc
                        )
                lineno, col_offset, end_lineno, end_col_offset = _frame_call_position(
                    cur
                )
                return CallsiteProvenance(
                    file_path=norm_str,
                    lineno=lineno,
                    col_offset=col_offset,
                    end_lineno=end_lineno,
                    end_col_offset=end_col_offset,
                    func_name=str(cur.f_code.co_name),
                )
            cur = cur.f_back
    finally:
        del frame
    return None


def _ensure_tracking_containers(
    fig: Any,
) -> tuple[dict[str, TrackedArtist], dict[tuple[int | None, str], int]]:
    tracked = getattr(fig, "_tracked_artists_store", None)
    if not isinstance(tracked, dict):
        tracked = {}
        setattr(fig, "_tracked_artists_store", tracked)
    seqs = getattr(fig, "_tracked_artist_seq", None)
    if not isinstance(seqs, dict):
        seqs = {}
        setattr(fig, "_tracked_artist_seq", seqs)
    return tracked, seqs


def _snapshot_source_file_on_capture(fig: Any, file_path: str) -> None:
    """Capture original file bytes and (dev, ino) once per script for conflict detection."""
    if not file_path or (file_path.startswith("<") and file_path.endswith(">")):
        return
    snaps = getattr(fig, "_captured_file_snapshots", None)
    if not isinstance(snaps, dict):
        snaps = {}
        setattr(fig, "_captured_file_snapshots", snaps)
    p = Path(file_path)
    if p in snaps:
        return
    try:
        st = os.lstat(p)
        if not p.is_symlink() and p.is_file():
            snaps[p] = (p.read_bytes(), (int(st.st_dev), int(st.st_ino)))
    except OSError as exc:
        _LOGGER.debug("Failed to snapshot source file %s on capture: %s", p, exc)


def update_captured_file_snapshot(
    fig: Any,
    path: Path,
    raw_bytes: bytes,
    dev_ino: tuple[int, int] | None,
) -> None:
    """Refresh the figure-level captured file snapshot after an editor save, undo, or reload."""
    snaps = getattr(fig, "_captured_file_snapshots", None)
    if not isinstance(snaps, dict):
        snaps = {}
        setattr(fig, "_captured_file_snapshots", snaps)
    snaps[path] = (raw_bytes, dev_ino)


def _register_callsite_owner(
    fig: Any,
    prov: CallsiteProvenance | None,
    call_method: str,
    kind: str,
    artist_id: str,
) -> tuple[dict[Any, Any] | None, tuple[str, int, int | None, str, str] | None]:
    """Register `(fig_uid, artist_id)` ownership under an immutable capture-time key."""
    if prov is None or not prov.file_path:
        return (None, None)
    fig_uid = getattr(fig, "_editor_fig_uid", None)
    if not isinstance(fig_uid, int):
        fig_uid = next(_FIG_UID_SEQ)
        setattr(fig, "_editor_fig_uid", fig_uid)
    slot_key = kind if call_method == "format" else "*"
    reg_key = (prov.file_path, prov.lineno, prov.col_offset, call_method, slot_key)
    ctx_reg = _EDIT_CALLSITE_REGISTRY.get()
    if ctx_reg is not None:
        ctx_reg.setdefault(reg_key, set()).add((fig_uid, artist_id))
        setattr(fig, "_editor_callsite_registry", ctx_reg)
        return (ctx_reg, reg_key)
    bucket = _ENV_CALLSITE_REGISTRY.setdefault(reg_key, {})
    for dead_uid in [u for u, (ref, _) in bucket.items() if ref() is None]:
        bucket.pop(dead_uid, None)
    try:
        bucket[fig_uid] = (weakref.ref(fig), artist_id)
    except TypeError:
        bucket[fig_uid] = (lambda: fig, artist_id)
    return (None, reg_key)


def count_callsite_owners(rec: TrackedArtist) -> int:
    """Return distinct figures owning ``rec``'s immutable capture-time callsite key."""
    reg_key = rec.ownership_key
    if reg_key is None:
        prov = rec.provenance
        if prov is None or not prov.file_path:
            return 0
        slot_key = rec.kind if rec.call_method == "format" else "*"
        reg_key = (
            prov.file_path,
            prov.lineno,
            prov.col_offset,
            rec.call_method,
            slot_key,
        )
    best = 0
    if isinstance(rec.callsite_registry, dict):
        owners = rec.callsite_registry.get(reg_key)
        if isinstance(owners, set):
            best = max(best, len({fig_uid for fig_uid, _ in owners}))
    env_bucket = _ENV_CALLSITE_REGISTRY.get(reg_key)
    if env_bucket:
        live = sum(1 for ref, _ in env_bucket.values() if ref() is not None)
        best = max(best, live)
    return best


def record_tracked_artist(
    fig: Any,
    *,
    kind: str,
    axes_id: int | None,
    call_method: str,
    props: dict[str, Any],
    binding: dict[str, Any] | None = None,
    gid: str | None = None,
    force: bool = False,
) -> TrackedArtist | None:
    """Record a tracked artist and its callsite provenance on ``fig`` when edit capture is active.

    Parameters
    ----------
    fig : Figure or None
        Owning figure instance.
    kind : str
        Artist category name.
    axes_id : int or None
        Owning axes ID, or ``None`` for figure-level artists.
    call_method : str
        Method name called by user code.
    props : dict of str to Any
        Editable property values captured at creation time.
    binding : dict of str to Any, optional
        Live figure slot binding metadata for in-place updates and sidecar replay.
    gid : str, optional
        Explicit stable artist identifier overriding the deterministic default.
    force : bool, default False
        Record even when global edit mode is inactive (used for synthesized artists).

    Returns
    -------
    TrackedArtist or None
        Recorded artist descriptor, or ``None`` when edit capture is inactive.
    """
    if fig is None or (not force and not is_edit_mode_active(fig)):
        return None
    tracked, seqs = _ensure_tracking_containers(fig)
    clean_gid = str(gid).strip() if gid is not None and str(gid).strip() else None
    if clean_gid is not None:
        artist_id = clean_gid
    elif kind == "suptitle":
        artist_id = "fig_suptitle"
    elif kind in _SINGLETON_KINDS and axes_id is not None:
        artist_id = f"ax{int(axes_id)}_{kind}"
    else:
        key = (int(axes_id) if axes_id is not None else None, kind)
        seq = seqs.get(key, 0)
        seqs[key] = seq + 1
        prefix = f"ax{int(axes_id)}" if axes_id is not None else "fig"
        artist_id = f"{prefix}_{kind}_{seq}"

    prov = None if force else capture_callsite()
    if prov is not None:
        _snapshot_source_file_on_capture(fig, prov.file_path)
    reg_ref, own_key = _register_callsite_owner(fig, prov, call_method, kind, artist_id)
    bind_dict = dict(binding) if binding is not None else {}
    if clean_gid is not None:
        bind_dict["custom_gid"] = clean_gid
    record = TrackedArtist(
        artist_id=artist_id,
        kind=kind,
        axes_id=int(axes_id) if axes_id is not None else None,
        call_method=call_method,
        provenance=prov,
        props=dict(props),
        binding=bind_dict,
        initial_props=dict(props),
        callsite_registry=reg_ref,
        ownership_key=own_key,
    )
    tracked[artist_id] = record
    return record


def record_format_artists(
    fig: Any,
    axes_id: int,
    *,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    title_color: str | None = None,
) -> None:
    """Record provenance for editable properties passed through ``Axes.format(...)``.

    Parameters
    ----------
    fig : Figure or None
        Owning figure instance.
    axes_id : int
        Target axes identifier.
    title, xlabel, ylabel : str, optional
        Text labels updated by ``format()``.
    xlim, ylim : tuple of (float, float), optional
        Numeric axis bounds updated by ``format()``.
    title_color : str, optional
        Optional title color override.
    """
    if fig is None or not is_edit_mode_active(fig):
        return
    prov = capture_callsite()
    if prov is not None:
        _snapshot_source_file_on_capture(fig, prov.file_path)
    tracked, _ = _ensure_tracking_containers(fig)

    def _put(kind: str, props: dict[str, Any]) -> None:
        aid = f"ax{int(axes_id)}_{kind}"
        reg_ref, own_key = _register_callsite_owner(fig, prov, "format", kind, aid)
        tracked[aid] = TrackedArtist(
            artist_id=aid,
            kind=kind,
            axes_id=int(axes_id),
            call_method="format",
            provenance=prov,
            props=props,
            binding={"slot_kind": "axes_config", "axes_id": int(axes_id), "kind": kind},
            initial_props=dict(props),
            callsite_registry=reg_ref,
            ownership_key=own_key,
        )

    if title is not None:
        t_props: dict[str, Any] = {"text": str(title)}
        if title_color is not None:
            t_props["color"] = str(title_color)
        _put("title", t_props)
    if xlabel is not None:
        _put("xlabel", {"text": str(xlabel)})
    if ylabel is not None:
        _put("ylabel", {"text": str(ylabel)})
    if xlim is not None:
        _put("xlim", {"xlim": [float(xlim[0]), float(xlim[1])]})
    if ylim is not None:
        _put("ylim", {"ylim": [float(ylim[0]), float(ylim[1])]})


def _unregister_cleared_owners(fig: Any, cleared: list[TrackedArtist]) -> None:
    """Remove cleared artist ownership entries from active callsite registries."""
    if not cleared:
        return
    fig_uid = getattr(fig, "_editor_fig_uid", None)
    if not isinstance(fig_uid, int):
        return
    tracked = getattr(fig, "_tracked_artists_store", None)
    remaining_keys = {
        rec.ownership_key
        for rec in (tracked.values() if isinstance(tracked, dict) else ())
        if rec.ownership_key is not None
    }
    for rec in cleared:
        reg_key = rec.ownership_key
        if reg_key is None:
            continue
        ctx_reg = rec.callsite_registry
        if isinstance(ctx_reg, dict):
            bucket = ctx_reg.get(reg_key)
            if isinstance(bucket, set):
                bucket.discard((fig_uid, rec.artist_id))
                if not bucket:
                    ctx_reg.pop(reg_key, None)
        if reg_key not in remaining_keys:
            env_bucket = _ENV_CALLSITE_REGISTRY.get(reg_key)
            if isinstance(env_bucket, dict):
                env_bucket.pop(fig_uid, None)
                if not env_bucket:
                    _ENV_CALLSITE_REGISTRY.pop(reg_key, None)


def clear_axes_tracking(fig: Any, axes_id: int) -> None:
    """Purge editor tracking records, ordinals, and metadata for one cleared axes."""
    if fig is None:
        return
    aid_int = int(axes_id)
    for meta_attr in ("_editor_ann_meta", "_editor_arrow_meta"):
        m_dict = getattr(fig, meta_attr, None)
        if isinstance(m_dict, dict):
            m_dict.pop(aid_int, None)
    tracked = getattr(fig, "_tracked_artists_store", None)
    cleared: list[TrackedArtist] = []
    if isinstance(tracked, dict) and tracked:
        drop_ids = [
            key
            for key, rec in tracked.items()
            if rec.axes_id == aid_int or rec.binding.get("axes_id") == aid_int
        ]
        for key in drop_ids:
            removed = tracked.pop(key, None)
            if removed is not None:
                cleared.append(removed)
    seqs = getattr(fig, "_tracked_artist_seq", None)
    if isinstance(seqs, dict) and seqs:
        for seq_k in [
            k for k in seqs if isinstance(k, tuple) and k and k[0] == aid_int
        ]:
            seqs.pop(seq_k, None)
    if cleared:
        _unregister_cleared_owners(fig, cleared)


def clear_figure_tracking(fig: Any) -> None:
    """Purge all editor tracking records, ordinals, and metadata for a cleared figure."""
    if fig is None:
        return
    for meta_attr in ("_editor_ann_meta", "_editor_arrow_meta"):
        m_dict = getattr(fig, meta_attr, None)
        if isinstance(m_dict, dict):
            m_dict.clear()
    tracked = getattr(fig, "_tracked_artists_store", None)
    cleared: list[TrackedArtist] = []
    if isinstance(tracked, dict) and tracked:
        cleared = list(tracked.values())
        tracked.clear()
    seqs = getattr(fig, "_tracked_artist_seq", None)
    if isinstance(seqs, dict):
        seqs.clear()
    if cleared:
        _unregister_cleared_owners(fig, cleared)


def get_tracked_artists(fig: Any) -> dict[str, TrackedArtist]:
    """Return the dictionary of tracked artists currently recorded on ``fig``.

    Parameters
    ----------
    fig : Figure
        Target figure instance.

    Returns
    -------
    dict of str to TrackedArtist
        Ordered mapping from ``artist_id`` to :class:`TrackedArtist`.
    """
    tracked = getattr(fig, "_tracked_artists_store", None)
    return dict(tracked) if isinstance(tracked, dict) else {}
