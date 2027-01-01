"""Symlink-safe, atomic, conflict-checked file storage and undo transactions for the live editor."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import stat
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ._spec_tree import find_axes_spec as _find_axes_spec
from .colors import rgba_to_hex

_LOGGER = logging.getLogger("plotato")
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)


class FileConflictError(RuntimeError):
    """Raised when a target file was modified externally since capture or last save."""


class TransactionalWriteError(OSError):
    """Raised when a multi-file save or undo fails and rolls back, carrying refreshed baselines."""

    def __init__(
        self,
        cause: BaseException,
        refreshed_baselines: dict[Path, FileBaseline],
    ) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.refreshed_baselines = refreshed_baselines


@dataclass(frozen=True)
class FileBaseline:
    """Immutable on-disk snapshot of a file used for conflict detection and mode preservation."""

    path: Path
    existed: bool
    sha256: str
    raw_bytes: bytes
    dev_ino: tuple[int, int] | None
    mode: int | None


@dataclass(frozen=True)
class UndoFileEntry:
    """Per-file before/after snapshot stored inside an atomic undo transaction."""

    path: Path
    existed_before: bool
    before_bytes: bytes
    before_mode: int | None
    after_bytes: bytes
    after_sha256: str
    after_dev_ino: tuple[int, int] | None


def normalize_destination_path(raw_path: str | Path) -> Path:
    """Normalize parent directory without following a leaf symlink."""
    p = Path(raw_path)
    parent = p.parent.resolve(strict=False)
    return parent / p.name


def assert_not_symlink(path: Path) -> None:
    """Reject any path whose leaf or ancestor check indicates a symlink destination."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(f"Refusing to access symlink destination: {path.name}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def snapshot_file(
    path: Path,
    *,
    captured_bytes: bytes | None = None,
    captured_dev_ino: tuple[int, int] | None = None,
) -> FileBaseline:
    """Capture an on-disk baseline for ``path``, rejecting leaf symlinks."""
    assert_not_symlink(path)
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return FileBaseline(
            path=path,
            existed=False,
            sha256="",
            raw_bytes=b"",
            dev_ino=None,
            mode=None,
        )
    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(f"Refusing to access symlink destination: {path.name}")
    if not stat.S_ISREG(st.st_mode):
        raise PermissionError(f"Destination is not a regular file: {path.name}")
    raw = captured_bytes if captured_bytes is not None else path.read_bytes()
    dev_ino = (
        captured_dev_ino
        if captured_dev_ino is not None
        else (int(st.st_dev), int(st.st_ino))
    )
    return FileBaseline(
        path=path,
        existed=True,
        sha256=_sha256_bytes(raw),
        raw_bytes=raw,
        dev_ino=dev_ino,
        mode=stat.S_IMODE(st.st_mode),
    )


def verify_matches_baseline(path: Path, baseline: FileBaseline) -> FileBaseline:
    """Verify current on-disk contents and file identity match ``baseline`` before writing."""
    current = snapshot_file(path)
    if baseline.existed != current.existed:
        raise FileConflictError(
            f"External file change detected for {path.name}; reload before saving."
        )
    if baseline.existed and current.sha256 != baseline.sha256:
        raise FileConflictError(
            f"External modification detected in {path.name}; reload before saving to avoid overwriting edits."
        )
    if (
        baseline.existed
        and baseline.dev_ino is not None
        and current.dev_ino is not None
        and baseline.dev_ino != current.dev_ino
    ):
        raise FileConflictError(
            f"File identity changed externally for {path.name}; reload before saving."
        )
    return current


def atomic_write_bytes(
    path: Path,
    content: bytes,
    *,
    mode: int | None = None,
) -> FileBaseline:
    """Atomically write ``content`` to ``path`` via a directory-relative temp file, preserving mode."""
    assert_not_symlink(path)
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".plotato_edit_{secrets.token_hex(8)}.tmp"
    tmp_path = parent / tmp_name

    dir_fd: int | None = None
    fd: int | None = None
    try:
        if hasattr(os, "O_DIRECTORY"):
            dir_fd = os.open(str(parent), os.O_RDONLY | _O_DIRECTORY)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW
            fd = os.open(
                tmp_name, flags, mode if mode is not None else 0o644, dir_fd=dir_fd
            )
        else:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW
            fd = os.open(str(tmp_path), flags, mode if mode is not None else 0o644)
        with os.fdopen(fd, "wb") as fh:
            fd = None
            fh.write(content)
            fh.flush()
            if mode is not None and hasattr(os, "fchmod"):
                os.fchmod(fh.fileno(), mode)
        assert_not_symlink(path)
        if dir_fd is not None:
            os.replace(tmp_name, path.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        else:
            os.replace(tmp_path, path)
    except Exception:
        if fd is not None:
            try:
                os.close(fd)
            except OSError as exc:
                _LOGGER.debug("Failed closing temp fd for %s: %s", tmp_path, exc)
        try:
            if dir_fd is not None:
                os.unlink(tmp_name, dir_fd=dir_fd)
            elif tmp_path.exists():
                tmp_path.unlink()
        except OSError as exc:
            _LOGGER.debug("Failed cleaning temp file %s: %s", tmp_path, exc)
        raise
    finally:
        if dir_fd is not None:
            try:
                os.close(dir_fd)
            except OSError as exc:
                _LOGGER.debug("Failed closing dir_fd for %s: %s", parent, exc)

    return snapshot_file(path)


def commit_transactional_writes(
    targets: list[tuple[Path, bytes, FileBaseline]],
) -> tuple[list[UndoFileEntry], dict[Path, FileBaseline]]:
    """Verify conflicts, write all targets atomically, and roll back completely if any write fails."""
    verified_before: list[tuple[Path, bytes, FileBaseline]] = []
    for path, new_bytes, expected in targets:
        cur = verify_matches_baseline(path, expected)
        verified_before.append((path, new_bytes, cur))

    committed: list[UndoFileEntry] = []
    new_baselines: dict[Path, FileBaseline] = {}
    try:
        for path, new_bytes, before in verified_before:
            after = atomic_write_bytes(path, new_bytes, mode=before.mode)
            committed.append(
                UndoFileEntry(
                    path=path,
                    existed_before=before.existed,
                    before_bytes=before.raw_bytes,
                    before_mode=before.mode,
                    after_bytes=new_bytes,
                    after_sha256=after.sha256,
                    after_dev_ino=after.dev_ino,
                )
            )
            new_baselines[path] = after
    except Exception as exc:
        refreshed: dict[Path, FileBaseline] = {}
        for entry in reversed(committed):
            try:
                if entry.existed_before:
                    refreshed[entry.path] = atomic_write_bytes(
                        entry.path, entry.before_bytes, mode=entry.before_mode
                    )
                else:
                    assert_not_symlink(entry.path)
                    entry.path.unlink(missing_ok=True)
                    refreshed[entry.path] = snapshot_file(entry.path)
            except OSError as rb_exc:
                _LOGGER.error(
                    "Rollback failed for %s after partial save error: %s",
                    entry.path,
                    rb_exc,
                )
        if refreshed and isinstance(exc, OSError):
            raise TransactionalWriteError(exc, refreshed) from exc
        raise
    return (committed, new_baselines)


def restore_transactional_undo(
    entries: list[UndoFileEntry],
) -> tuple[list[str], dict[Path, FileBaseline]]:
    """Verify no external post-save edits or inode swaps occurred, then atomically restore all files."""
    for entry in entries:
        cur = snapshot_file(entry.path)
        if not cur.existed or cur.sha256 != entry.after_sha256:
            raise FileConflictError(
                f"Cannot undo: {entry.path.name} was modified externally after the last save."
            )
        if (
            entry.after_dev_ino is not None
            and cur.dev_ino is not None
            and cur.dev_ino != entry.after_dev_ino
        ):
            raise FileConflictError(
                f"Cannot undo: {entry.path.name} was replaced externally after the last save."
            )

    restored_entries: list[UndoFileEntry] = []
    new_baselines: dict[Path, FileBaseline] = {}
    restored_names: list[str] = []
    try:
        for entry in reversed(entries):
            if entry.existed_before:
                bl = atomic_write_bytes(
                    entry.path, entry.before_bytes, mode=entry.before_mode
                )
            else:
                assert_not_symlink(entry.path)
                entry.path.unlink(missing_ok=True)
                bl = snapshot_file(entry.path)
            restored_entries.append(entry)
            new_baselines[entry.path] = bl
            restored_names.append(entry.path.name)
    except Exception as exc:
        refreshed: dict[Path, FileBaseline] = {}
        for entry in reversed(restored_entries):
            try:
                refreshed[entry.path] = atomic_write_bytes(
                    entry.path, entry.after_bytes, mode=entry.before_mode
                )
            except OSError as rb_exc:
                _LOGGER.error("Undo rollback failed for %s: %s", entry.path, rb_exc)
        if refreshed and isinstance(exc, OSError):
            raise TransactionalWriteError(exc, refreshed) from exc
        raise
    return (restored_names, new_baselines)


def capture_axes_inversion_flags(fig: Any) -> dict[int, dict[str, bool]]:
    """Snapshot per-axes automatic vs user inversion and limit flags for lossless restoration."""
    out: dict[int, dict[str, bool]] = {}
    for group in (
        getattr(fig, "_axes", ()),
        getattr(fig, "_added_axes", ()),
        getattr(fig, "_live_axes_wrappers", ()),
    ):
        for ax in group:
            ax_id = getattr(ax, "_id", None)
            if not isinstance(ax_id, int) or ax_id in out:
                continue
            out[ax_id] = {
                "_invert_x": bool(getattr(ax, "_invert_x", False)),
                "_invert_y": bool(getattr(ax, "_invert_y", False)),
                "_auto_inverted_x": bool(getattr(ax, "_auto_inverted_x", False)),
                "_auto_inverted_y": bool(getattr(ax, "_auto_inverted_y", False)),
                "_user_invert_x": bool(getattr(ax, "_user_invert_x", False)),
                "_user_invert_y": bool(getattr(ax, "_user_invert_y", False)),
                "_user_xlim": bool(getattr(ax, "_user_xlim", False)),
                "_user_ylim": bool(getattr(ax, "_user_ylim", False)),
                "_seen_non_decreasing_x": bool(
                    getattr(ax, "_seen_non_decreasing_x", False)
                ),
                "_seen_non_decreasing_y": bool(
                    getattr(ax, "_seen_non_decreasing_y", False)
                ),
            }
    return out


def refresh_undo_identities(
    undo_stack: list[Any], baselines: dict[Path, FileBaseline]
) -> None:
    """Refresh ``after_dev_ino`` on the newest matching undo frame per editor-written path."""
    for path, bl in baselines.items():
        if not bl.existed or bl.dev_ino is None:
            continue
        for tx in reversed(undo_stack):
            matched_idx: int | None = None
            for idx, entry in enumerate(tx.file_entries):
                if entry.path == path:
                    matched_idx = idx
                    break
            if matched_idx is not None:
                entry = tx.file_entries[matched_idx]
                if bl.sha256 == entry.after_sha256:
                    tx.file_entries[matched_idx] = replace(
                        entry, after_dev_ino=bl.dev_ino
                    )
                break


@dataclass
class UndoTransaction:
    """Complete rollback frame for an atomic multi-file editor save."""

    file_entries: list[UndoFileEntry]
    spec_before: str
    props_before: dict[str, dict[str, Any]]
    initial_props_before: dict[str, dict[str, Any]]
    provenance_before: dict[str, Any]
    reset_spec_before: str
    reset_props_before: dict[str, dict[str, Any]]
    axes_flags_before: dict[int, dict[str, bool]]
    reset_axes_flags_before: dict[int, dict[str, bool]]
    sidecar_keys_before: dict[str, str | None] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.sidecar_keys_before is None:
            self.sidecar_keys_before = {}


def reload_script_into_figure(script_path: Path) -> Any | None:
    """Re-execute an allowlisted user script in capture mode and return its last Figure."""
    assert_not_symlink(script_path)
    from ._editor_capture import edit_mode
    from .figure import Figure

    captured_figs: list[Any] = []
    orig_show = Figure.show

    def _capture_show(fig_self: Any, *args: Any, **kwargs: Any) -> Any:
        captured_figs.append(fig_self)
        return fig_self

    Figure.show = _capture_show  # type: ignore[method-assign]
    try:
        source = script_path.read_bytes().decode("utf-8")
        code_obj = compile(source, str(script_path), "exec")
        ns: dict[str, Any] = {
            "__name__": "__main__",
            "__file__": str(script_path),
        }
        with edit_mode(True):
            exec(code_obj, ns, ns)
        if not captured_figs:
            for val in ns.values():
                if isinstance(val, Figure):
                    captured_figs.append(val)
    finally:
        Figure.show = orig_show  # type: ignore[method-assign]
    return captured_figs[-1] if captured_figs else None


def sidecar_entry_matches_fingerprint(
    entry: dict[str, Any],
    kind: str,
    axes_id: int | None,
    rec_fp: dict[str, Any] | None,
) -> bool:
    """Return ``True`` when an existing sidecar entry's identity matches ``rec_fp``."""
    if entry.get("kind") is not None and entry.get("kind") != kind:
        return False
    if entry.get("axes_id") is not None and entry.get("axes_id") != axes_id:
        return False
    prev_match = entry.get("match")
    if not isinstance(prev_match, dict) or rec_fp is None:
        return True
    if "custom_gid" in prev_match or "custom_gid" in rec_fp:
        return prev_match.get("custom_gid") == rec_fp.get("custom_gid")
    if "text" in prev_match and prev_match["text"] != rec_fp.get("text"):
        return False
    if "coord_space" in prev_match and prev_match["coord_space"] != rec_fp.get(
        "coord_space"
    ):
        return False
    if "container" in prev_match and prev_match["container"] != rec_fp.get("container"):
        return False
    for pair_k in ("xy", "xytext"):
        if pair_k in prev_match and isinstance(prev_match[pair_k], (list, tuple)):
            rv = rec_fp.get(pair_k)
            if not (isinstance(rv, (list, tuple)) and len(rv) == 2):
                return False
            if (
                abs(float(rv[0]) - float(prev_match[pair_k][0])) > 1e-4
                or abs(float(rv[1]) - float(prev_match[pair_k][1])) > 1e-4
            ):
                return False
    if "x" in prev_match and "y" in prev_match:
        rx, ry = rec_fp.get("x"), rec_fp.get("y")
        if not isinstance(rx, (int, float)) or not isinstance(ry, (int, float)):
            return False
        if (
            abs(float(rx) - float(prev_match["x"])) > 1e-4
            or abs(float(ry) - float(prev_match["y"])) > 1e-4
        ):
            return False
    return True


def capture_sidecar_keys(tracked: dict[str, Any]) -> dict[str, str | None]:
    """Snapshot cached artist-to-sidecar-key bindings across tracked artists."""
    return {
        aid: (
            str(rec.binding["sidecar_key"])
            if isinstance(rec.binding.get("sidecar_key"), str)
            else None
        )
        for aid, rec in tracked.items()
    }


def apply_sidecar_key_updates(
    tracked: dict[str, Any], updates: dict[str, str | None]
) -> None:
    """Refresh or invalidate cached ``sidecar_key`` bindings after Save or Undo."""
    for aid, skey in updates.items():
        rec = tracked.get(aid)
        if rec is None:
            continue
        if skey is None:
            rec.binding.pop("sidecar_key", None)
        else:
            rec.binding["sidecar_key"] = skey


def resolve_existing_sidecar_key(
    aid: str,
    rec: Any | None,
    rec_fp: dict[str, Any] | None,
    original_tweaks: dict[str, dict[str, Any]],
) -> str | None:
    """Resolve the existing sidecar key corresponding to live artist ``(aid, rec)``.

    Always validates cached ``sidecar_key`` bindings against the original pre-save
    sidecar snapshot and artist identity so deleted or reused keys can never be
    claimed by an unrelated artist.
    """
    if rec is not None:
        bound_key = rec.binding.get("sidecar_key")
        if (
            isinstance(bound_key, str)
            and bound_key in original_tweaks
            and sidecar_entry_matches_fingerprint(
                original_tweaks[bound_key], rec.kind, rec.axes_id, rec_fp
            )
        ):
            return bound_key
    if aid in original_tweaks and (
        rec is None
        or sidecar_entry_matches_fingerprint(
            original_tweaks[aid], rec.kind, rec.axes_id, rec_fp
        )
    ):
        return aid
    if rec is not None:
        matches = [
            k
            for k, ent in original_tweaks.items()
            if isinstance(ent, dict)
            and isinstance(ent.get("match"), dict)
            and sidecar_entry_matches_fingerprint(ent, rec.kind, rec.axes_id, rec_fp)
        ]
        if len(matches) == 1:
            return matches[0]
    return None


def allocate_fresh_sidecar_key(
    aid: str, merged_tweaks: dict[str, dict[str, Any]]
) -> str:
    """Pick ``aid`` if unused, otherwise a unique non-colliding sibling key."""
    if aid not in merged_tweaks:
        return aid
    idx = 1
    while f"{aid}__{idx}" in merged_tweaks:
        idx += 1
    return f"{aid}__{idx}"


def capture_proxy_defaults(fig: Any) -> None:
    """Record original inherited defaults on live ``_TextProxy`` instances before mutations."""
    proxies: list[Any] = list(getattr(fig, "texts", ()))
    for ax in getattr(fig, "_axes", ()):
        proxies.extend(getattr(ax, "texts", ()))
    for proxy in proxies:
        if not hasattr(proxy, "_editor_default_fontsize"):
            proxy._editor_default_fontsize = getattr(proxy, "_fontsize", 8.5)
        if not hasattr(proxy, "_editor_default_color"):
            proxy._editor_default_color = getattr(proxy, "_color", None)
        if not hasattr(proxy, "_editor_default_ha"):
            proxy._editor_default_ha = getattr(proxy, "_ha", "left")
        if not hasattr(proxy, "_editor_default_va"):
            proxy._editor_default_va = getattr(proxy, "_va", "center")


def sync_live_text_proxies(fig: Any) -> None:
    """Synchronize live Python ``ax.texts`` and ``fig.texts`` proxies from native spec."""
    capture_proxy_defaults(fig)
    spec_doc: dict[str, Any] = json.loads(fig.to_json())
    fig_anns = spec_doc.get("annotations") or []

    def _sync_list(proxies: Any, ax_anns: list[Any]) -> None:
        for proxy in proxies:
            ann_idx = getattr(proxy, "_bind_ann_idx", None)
            bind_kind = getattr(proxy, "_bind_kind", None)
            if not isinstance(ann_idx, int):
                continue
            src_list = fig_anns if bind_kind == "figure" else ax_anns
            if not (0 <= ann_idx < len(src_list)):
                continue
            ann = src_list[ann_idx]
            if not isinstance(ann, dict):
                continue
            if "text" in ann:
                proxy._text = str(ann["text"])
            if "x" in ann and "y" in ann:
                proxy._position = (float(ann["x"]), float(ann["y"]))
            proxy._fontsize = (
                float(ann["font_size"])
                if ann.get("font_size") is not None
                else getattr(proxy, "_editor_default_fontsize", 8.5)
            )
            proxy._ha = (
                str(ann["align"]).lower()
                if ann.get("align") is not None
                else getattr(proxy, "_editor_default_ha", "left")
            )
            proxy._va = (
                str(ann["valign"]).lower()
                if ann.get("valign") is not None
                else getattr(proxy, "_editor_default_va", "center")
            )
            if isinstance(ann.get("color"), dict):
                c = ann["color"]
                proxy._color = rgba_to_hex(
                    (
                        float(c.get("r", 0.0)),
                        float(c.get("g", 0.0)),
                        float(c.get("b", 0.0)),
                        float(c.get("a", 1.0)),
                    ),
                    include_alpha=(float(c.get("a", 1.0)) < 0.999),
                )
            else:
                proxy._color = getattr(proxy, "_editor_default_color", None)

    _sync_list(getattr(fig, "texts", ()), [])
    for ax in getattr(fig, "_axes", ()):
        ax_spec = _find_axes_spec(spec_doc, int(ax._id))
        ax_anns = (
            (ax_spec.get("annotations") or []) if isinstance(ax_spec, dict) else []
        )
        _sync_list(getattr(ax, "texts", ()), ax_anns)


def sync_applied_tweak_to_tracked(
    tracked: Any,
    aid_s: str,
    eff_kind: str | None,
    eff_ax_id: int | None,
    binding: dict[str, Any],
    changes: dict[str, Any],
) -> None:
    """Bind ``aid_s`` onto the unique matching live ``TrackedArtist`` after tweak replay."""
    if not isinstance(tracked, dict):
        return
    matched_recs: list[Any] = []
    for rec in tracked.values():
        if rec.kind != eff_kind or rec.axes_id != eff_ax_id:
            continue
        rb = rec.binding
        same_slot = (
            (
                eff_kind == "text"
                and rb.get("ann_idx") == binding.get("ann_idx")
                and bool(rb.get("is_figure_ann")) == bool(binding.get("is_figure_ann"))
            )
            or (
                eff_kind == "annotate"
                and binding.get("slot_kind") == "axes_annotation"
                and rb.get("slot_kind") == "axes_annotation"
                and rb.get("ann_idx") == binding.get("ann_idx")
            )
            or (
                eff_kind == "annotate"
                and binding.get("slot_kind") != "axes_annotation"
                and (
                    (
                        rb.get("arrow_seq") is not None
                        and rb.get("arrow_seq") == binding.get("arrow_seq")
                    )
                    or (
                        rb.get("patch_idx") is not None
                        and rb.get("patch_idx") == binding.get("patch_idx")
                    )
                )
            )
            or (eff_kind in ("title", "xlabel", "ylabel", "xlim", "ylim", "suptitle"))
            or (
                eff_kind == "legend"
                and (
                    (
                        rb.get("legend_id") is not None
                        and rb.get("legend_id") == binding.get("legend_id")
                    )
                    or rb.get("guide_idx") == binding.get("guide_idx")
                )
            )
        )
        if same_slot:
            matched_recs.append(rec)
    if len(matched_recs) == 1:
        matched_recs[0].binding["sidecar_key"] = aid_s
        matched_recs[0].props.update(changes)
