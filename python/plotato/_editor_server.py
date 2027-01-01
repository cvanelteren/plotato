"""Loopback-only HTTP server and session lifecycle for Plotato's interactive figure editor."""

from __future__ import annotations

import copy
import hmac
import json
import logging
import secrets
import subprocess
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ._editor_apply import (
    apply_artist_changes_to_figure,
    capture_proxy_defaults,
    ensure_tracked_artists_for_editor,
    serialize_editor_artists,
    sync_live_text_proxies,
)
from ._editor_capture import (
    CallsiteProvenance,
    TrackedArtist,
    update_captured_file_snapshot,
)
from ._editor_http import make_editor_request_handler
from ._editor_rewrite import plan_rewrites
from ._editor_storage import (
    FileBaseline,
    FileConflictError,
    TransactionalWriteError,
    UndoTransaction,
    apply_sidecar_key_updates,
    assert_not_symlink,
    capture_axes_inversion_flags,
    capture_sidecar_keys,
    commit_transactional_writes,
    normalize_destination_path,
    refresh_undo_identities,
    reload_script_into_figure,
    restore_transactional_undo,
    snapshot_file,
    verify_matches_baseline,
)

_LOGGER = logging.getLogger("plotato")
_PAIR_TTL_SEC = 120.0


class _LoopbackThreadingServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class EditorSession:
    """Loopback-only local web/GPUI editor session bound to a live :class:`plotato.Figure`.

    Parameters
    ----------
    fig : Figure
        Live figure instance to inspect and mutate interactively.
    script_path : str or Path, optional
        Optional fallback user script path used when no provenance was captured
        during figure creation.
    host : str, default "127.0.0.1"
        Bind address; strictly restricted to ``"127.0.0.1"`` for loopback safety.
    port : int, default 0
        TCP port to bind (``0`` picks an ephemeral free port automatically).
    title : str, default "Plotato Studio Editor"
        Window or browser tab title displayed in the studio shell.

    Examples
    --------
    >>> import plotato as plt
    >>> fig, ax = plt.subplots()
    >>> ax.plot([0.0, 1.0], [0.0, 1.0])
    >>> with plt.EditorSession(fig) as session:
    ...     assert session.url.startswith("http://127.0.0.1:")
    """

    def __init__(
        self,
        fig: Any,
        *,
        script_path: str | Path | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        title: str = "Plotato Studio Editor",
    ) -> None:
        if host != "127.0.0.1":
            raise ValueError(
                f"Editor server must bind strictly to loopback 127.0.0.1, got {host!r}"
            )
        self._fig = fig
        self._host = host
        self._requested_port = int(port)
        self._title = str(title)
        self._token = secrets.token_urlsafe(24)
        self._session_id = secrets.token_hex(8)
        self._pair_code: str | None = secrets.token_urlsafe(12)
        self._pair_expires_at: float = time.monotonic() + _PAIR_TTL_SEC
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._server: _LoopbackThreadingServer | None = None
        self._thread: threading.Thread | None = None
        self._gpui_proc: subprocess.Popen[bytes] | None = None
        self._child_monitor: threading.Thread | None = None
        self._backend: str = "headless"
        self._revision: int = 0

        capture_proxy_defaults(self._fig)
        ensure_tracked_artists_for_editor(self._fig)
        self._initial_spec_json: str = self._fig.to_json()
        self._initial_props: dict[str, dict[str, Any]] = self._capture_all_props()
        self._initial_axes_flags: dict[int, dict[str, bool]] = (
            capture_axes_inversion_flags(self._fig)
        )
        self._pending_changes: dict[str, dict[str, Any]] = {}
        self._undo_stack: list[UndoTransaction] = []

        self._allowed_source_files: set[Path] = set()
        self._allowed_sidecar_files: set[Path] = set()
        self._primary_script: Path | None = None
        self._default_sidecar: Path | None = None
        self._file_baselines: dict[Path, FileBaseline] = {}

        self._init_allowlist(script_path)

    def _tracked_map(self) -> dict[str, TrackedArtist]:
        store = getattr(self._fig, "_tracked_artists_store", None)
        return store if isinstance(store, dict) else {}

    def _capture_all_props(self) -> dict[str, dict[str, Any]]:
        return {
            aid: copy.deepcopy(rec.props) for aid, rec in self._tracked_map().items()
        }

    def _capture_all_initial_props(self) -> dict[str, dict[str, Any]]:
        return {
            aid: copy.deepcopy(rec.initial_props)
            for aid, rec in self._tracked_map().items()
        }

    def _capture_all_provenance(self) -> dict[str, CallsiteProvenance | None]:
        return {aid: rec.provenance for aid, rec in self._tracked_map().items()}

    def _init_allowlist(self, script_path: str | Path | None) -> None:
        """Build symlink-independent allowlist and capture content baselines."""
        captured_snaps = getattr(self._fig, "_captured_file_snapshots", None)
        cap_map: dict[Path, Any] = (
            dict(captured_snaps) if isinstance(captured_snaps, dict) else {}
        )
        candidates: list[Path] = []
        for rec in self._tracked_map().values():
            if rec.provenance is not None and rec.provenance.file_path:
                raw = rec.provenance.file_path
                if not (raw.startswith("<") and raw.endswith(">")):
                    p = normalize_destination_path(raw)
                    if p.exists() and not p.is_symlink() and p.is_file():
                        candidates.append(p)
        if script_path is not None:
            sp = normalize_destination_path(script_path)
            if not sp.is_symlink() and sp.is_file():
                candidates.append(sp)

        for p in candidates:
            self._allowed_source_files.add(p)
            sc = p.parent / f"{p.stem}.tweaks.json"
            self._allowed_sidecar_files.add(sc)
            if self._primary_script is None:
                self._primary_script = p

        if self._primary_script is not None:
            self._default_sidecar = (
                self._primary_script.parent / f"{self._primary_script.stem}.tweaks.json"
            )
            self._allowed_sidecar_files.add(self._default_sidecar)
        elif script_path is not None:
            sp = normalize_destination_path(script_path)
            self._default_sidecar = sp.parent / f"{sp.stem}.tweaks.json"
            self._allowed_sidecar_files.add(self._default_sidecar)

        for p in self._allowed_source_files:
            try:
                cap_entry = cap_map.get(p)
                cap_bytes: bytes | None = None
                cap_dev_ino: tuple[int, int] | None = None
                if isinstance(cap_entry, tuple) and len(cap_entry) == 2:
                    raw_b, raw_di = cap_entry
                    cap_bytes = raw_b if isinstance(raw_b, bytes) else None
                    cap_dev_ino = raw_di if isinstance(raw_di, tuple) else None
                elif isinstance(cap_entry, bytes):
                    cap_bytes = cap_entry
                self._file_baselines[p] = snapshot_file(
                    p, captured_bytes=cap_bytes, captured_dev_ino=cap_dev_ino
                )
            except (OSError, PermissionError) as exc:
                _LOGGER.debug("Skipping baseline snapshot for %s: %s", p, exc)
        for sc in self._allowed_sidecar_files:
            try:
                self._file_baselines[sc] = snapshot_file(sc)
            except (OSError, PermissionError) as exc:
                _LOGGER.debug("Skipping sidecar baseline snapshot for %s: %s", sc, exc)

    def _refresh_captured_snapshots(self, baselines: dict[Path, FileBaseline]) -> None:
        for p, bl in baselines.items():
            if p in self._allowed_source_files and bl.existed:
                update_captured_file_snapshot(self._fig, p, bl.raw_bytes, bl.dev_ino)

    def _has_external_change(self) -> bool:
        for p in self._allowed_source_files:
            bl = self._file_baselines.get(p)
            if bl is None:
                continue
            try:
                cur = snapshot_file(p)
                if (
                    cur.existed != bl.existed
                    or cur.sha256 != bl.sha256
                    or (
                        bl.dev_ino is not None
                        and cur.dev_ino is not None
                        and cur.dev_ino != bl.dev_ino
                    )
                ):
                    return True
            except (OSError, PermissionError):
                return True
        return False

    def _is_path_allowed(
        self,
        raw_path: str | Path,
        *,
        allow_source: bool = True,
        allow_sidecar: bool = True,
    ) -> Path | None:
        """Normalize ``raw_path`` without following leaf symlinks and verify strict allowlist."""
        try:
            norm = normalize_destination_path(raw_path)
            assert_not_symlink(norm)
        except (OSError, PermissionError, RuntimeError, ValueError):
            return None
        if allow_source and norm in self._allowed_source_files:
            return norm
        if allow_sidecar and norm in self._allowed_sidecar_files:
            return norm
        return None

    @property
    def token(self) -> str:
        """Return the per-session cryptographic authentication token."""
        return self._token

    @property
    def pair_code(self) -> str | None:
        """Return the active one-time browser pairing code, or ``None`` once consumed."""
        return self._pair_code

    @property
    def port(self) -> int:
        """Return the bound loopback TCP port, or ``0`` before :meth:`start`."""
        if self._server is None:
            return 0
        return int(self._server.server_address[1])

    @property
    def base_url(self) -> str:
        """Return the loopback base URL without query token."""
        return f"http://{self._host}:{self.port}"

    @property
    def url(self) -> str:
        """Return the token-free loopback studio launch URL."""
        return f"{self.base_url}/"

    @property
    def is_running(self) -> bool:
        """Return ``True`` while the background HTTP server thread is alive."""
        return self._server is not None and not self._stop_event.is_set()

    @property
    def backend(self) -> str:
        """Return the active interactive editor frontend (``"gpui"``, ``"web"``, or ``"headless"``)."""
        return self._backend

    def attach_gpui_process(self, proc: subprocess.Popen[bytes]) -> None:
        """Attach a native GPUI viewer subprocess and monitor it for clean teardown on exit."""
        self._gpui_proc = proc
        self._backend = "gpui"

        def _watch_child() -> None:
            while not self._stop_event.wait(timeout=0.25):
                if proc.poll() is not None:
                    self.stop()
                    break

        self._child_monitor = threading.Thread(
            target=_watch_child,
            name="plotato-editor-child-monitor",
            daemon=True,
        )
        self._child_monitor.start()

    def _consume_pair_code(self, provided: str) -> str | None:
        if (
            not provided
            or self._pair_code is None
            or time.monotonic() > self._pair_expires_at
        ):
            return None
        if not hmac.compare_digest(provided, self._pair_code):
            return None
        self._pair_code = None
        return self._token

    def _current_preview(self, *, force_sidecar: bool = False) -> dict[str, Any]:
        try:
            plan = plan_rewrites(
                self._tracked_map(),
                self._pending_changes,
                default_sidecar_path=self._default_sidecar,
                force_sidecar=force_sidecar,
            )
            return plan.to_preview_dict()
        except (ValueError, PermissionError) as exc:
            return {
                "source_diffs": [],
                "sidecar": None,
                "diagnostics": [],
                "has_source_changes": False,
                "has_sidecar_changes": False,
                "error": str(exc),
            }

    def _build_state_payload(self, *, include_spec: bool = False) -> dict[str, Any]:
        layout_doc = json.loads(self._fig.layout_json())
        svg = "" if include_spec else self._fig.to_svg()
        artists = serialize_editor_artists(self._fig, layout_doc=layout_doc)
        payload: dict[str, Any] = {
            "session_id": self._session_id,
            "svg": svg,
            "layout": layout_doc,
            "artists": artists,
            "dirty_changes": copy.deepcopy(self._pending_changes),
            "preview": self._current_preview(),
            "can_undo": bool(self._undo_stack),
            "undo_depth": len(self._undo_stack),
            "script_name": self._primary_script.name if self._primary_script else "",
            "sidecar_name": self._default_sidecar.name if self._default_sidecar else "",
            "source_files": [str(p) for p in sorted(self._allowed_source_files)],
            "sidecar_path": (
                str(self._default_sidecar) if self._default_sidecar else None
            ),
            "external_change": self._has_external_change(),
            "revision": self._revision,
        }
        if include_spec:
            payload["spec_json"] = self._fig.to_json()
        return payload

    def _apply_updates_transactional(
        self,
        items: list[tuple[str, dict[str, Any]]],
        *,
        include_spec: bool = False,
    ) -> dict[str, Any]:
        if not items:
            raise ValueError("No updates provided")
        snap_spec = self._fig.to_json()
        snap_props = self._capture_all_props()
        snap_axes_flags = capture_axes_inversion_flags(self._fig)
        snap_pending = copy.deepcopy(self._pending_changes)
        try:
            for artist_id, changes in items:
                if not isinstance(artist_id, str) or not artist_id:
                    raise ValueError("artist_id must be a non-empty string")
                if not isinstance(changes, dict) or not changes:
                    raise ValueError("changes must be a non-empty dict")
                ok = apply_artist_changes_to_figure(self._fig, artist_id, changes)
                if not ok:
                    raise ValueError(f"Unable to apply changes to artist {artist_id!r}")
                bucket = self._pending_changes.setdefault(artist_id, {})
                bucket.update(changes)
        except Exception:
            self._fig._restore_spec_json(snap_spec, axes_state_override=snap_axes_flags)
            sync_live_text_proxies(self._fig)
            tracked = self._tracked_map()
            for aid, props in snap_props.items():
                if aid in tracked:
                    tracked[aid].props = props
            self._pending_changes = snap_pending
            raise
        self._revision += 1
        return self._build_state_payload(include_spec=include_spec)

    def _reset_edits(self, *, include_spec: bool = False) -> dict[str, Any]:
        self._fig._restore_spec_json(
            self._initial_spec_json, axes_state_override=self._initial_axes_flags
        )
        sync_live_text_proxies(self._fig)
        tracked = self._tracked_map()
        for aid, props in self._initial_props.items():
            if aid in tracked:
                tracked[aid].props = copy.deepcopy(props)
        self._pending_changes.clear()
        self._revision += 1
        return self._build_state_payload(include_spec=include_spec)

    def _save(
        self,
        *,
        mode: str = "code",
        target_path: str | None = None,
        include_spec: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        force_sidecar = str(mode).strip().lower() == "sidecar"
        sidecar_override: Path | None = self._default_sidecar
        if target_path is not None:
            resolved = self._is_path_allowed(
                target_path,
                allow_source=(not force_sidecar),
                allow_sidecar=True,
            )
            if resolved is None:
                return (
                    HTTPStatus.FORBIDDEN,
                    {"error": "Target path is outside the allowed session files"},
                )
            if resolved in self._allowed_sidecar_files:
                sidecar_override = resolved

        try:
            for cand in self._allowed_source_files | self._allowed_sidecar_files:
                assert_not_symlink(cand)
            if sidecar_override is not None:
                assert_not_symlink(sidecar_override)
            tracked_map = self._tracked_map()
            affected_sources: set[Path] = set()
            for aid, ch in self._pending_changes.items():
                if not ch:
                    continue
                rec = tracked_map.get(aid)
                if (
                    rec is not None
                    and rec.provenance is not None
                    and rec.provenance.file_path
                ):
                    norm_src = normalize_destination_path(rec.provenance.file_path)
                    if norm_src in self._allowed_source_files:
                        affected_sources.add(norm_src)
            if not force_sidecar and self._primary_script in self._allowed_source_files:
                affected_sources.add(self._primary_script)
            for src_p in affected_sources:
                bl = self._file_baselines.get(src_p)
                if bl is not None:
                    verify_matches_baseline(src_p, bl)
            plan = plan_rewrites(
                tracked_map,
                self._pending_changes,
                default_sidecar_path=sidecar_override,
                force_sidecar=force_sidecar,
            )
        except FileConflictError as exc:
            return (HTTPStatus.CONFLICT, {"error": str(exc), "conflict": True})
        except PermissionError as exc:
            return (HTTPStatus.FORBIDDEN, {"error": str(exc)})
        except ValueError as exc:
            return (HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        writes: list[tuple[Path, bytes, FileBaseline]] = []
        saved_files: list[str] = []
        sidecar_files: list[str] = []

        for sp, rw in plan.source_rewrites.items():
            if not rw.unified_diff:
                continue
            allowed = self._is_path_allowed(sp, allow_source=True, allow_sidecar=False)
            if allowed is None:
                return (
                    HTTPStatus.FORBIDDEN,
                    {"error": f"Source file is not in allowlist: {sp.name}"},
                )
            bl = self._file_baselines.get(allowed) or snapshot_file(allowed)
            writes.append((allowed, rw.updated_text.encode("utf-8"), bl))
            saved_files.append(allowed.name)

        if plan.sidecar_path is not None and plan.sidecar_diff:
            sc_p = self._is_path_allowed(
                plan.sidecar_path, allow_source=False, allow_sidecar=True
            )
            if sc_p is None:
                return (
                    HTTPStatus.FORBIDDEN,
                    {
                        "error": f"Sidecar file is not in allowlist: {plan.sidecar_path.name}"
                    },
                )
            bl = self._file_baselines.get(sc_p) or snapshot_file(sc_p)
            writes.append((sc_p, plan.sidecar_updated.encode("utf-8"), bl))
            sidecar_files.append(sc_p.name)

        if not writes:
            return (
                HTTPStatus.BAD_REQUEST,
                {"error": "No destination file or pending changes available to save"},
            )

        prev_prov = self._capture_all_provenance()
        prev_init_props = self._capture_all_initial_props()
        prev_sidecar_keys = capture_sidecar_keys(self._tracked_map())
        prev_reset_spec = self._initial_spec_json
        prev_reset_props = copy.deepcopy(self._initial_props)
        prev_reset_axes_flags = copy.deepcopy(self._initial_axes_flags)
        spec_before = self._fig.to_json()
        props_before = self._capture_all_props()
        axes_flags_before = capture_axes_inversion_flags(self._fig)

        try:
            undo_entries, new_baselines = commit_transactional_writes(writes)
        except FileConflictError as exc:
            return (HTTPStatus.CONFLICT, {"error": str(exc), "conflict": True})
        except PermissionError as exc:
            return (HTTPStatus.FORBIDDEN, {"error": str(exc)})
        except TransactionalWriteError as exc:
            self._file_baselines.update(exc.refreshed_baselines)
            self._refresh_captured_snapshots(exc.refreshed_baselines)
            refresh_undo_identities(self._undo_stack, exc.refreshed_baselines)
            return (
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": f"Save failed (all changes rolled back): {exc}"},
            )
        except OSError as exc:
            return (
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": f"Save failed (all changes rolled back): {exc}"},
            )

        self._file_baselines.update(new_baselines)
        self._refresh_captured_snapshots(new_baselines)
        tracked = self._tracked_map()
        src_fields_by_aid: dict[str, set[str]] = {}
        for diag in plan.diagnostics:
            if diag.mode == "source":
                src_fields_by_aid.setdefault(diag.artist_id, set()).add(diag.field)
        for rw in plan.source_rewrites.values():
            for aid, (nl, nc, nel, nec) in rw.updated_provenance.items():
                rec = tracked.get(aid)
                if rec is not None and rec.provenance is not None:
                    rec.provenance = CallsiteProvenance(
                        file_path=rec.provenance.file_path,
                        lineno=nl,
                        col_offset=nc,
                        func_name=rec.provenance.func_name,
                        end_lineno=nel,
                        end_col_offset=nec,
                    )
        for aid, sfields in src_fields_by_aid.items():
            rec = tracked.get(aid)
            if rec is not None:
                for sf in sfields:
                    if sf in rec.props:
                        rec.initial_props[sf] = copy.deepcopy(rec.props[sf])
        apply_sidecar_key_updates(tracked, plan.sidecar_key_updates)

        self._undo_stack.append(
            UndoTransaction(
                file_entries=undo_entries,
                spec_before=prev_reset_spec,
                props_before=prev_reset_props,
                initial_props_before=prev_init_props,
                provenance_before=prev_prov,
                reset_spec_before=prev_reset_spec,
                reset_props_before=prev_reset_props,
                axes_flags_before=prev_reset_axes_flags,
                reset_axes_flags_before=prev_reset_axes_flags,
                sidecar_keys_before=prev_sidecar_keys,
            )
        )
        self._initial_spec_json = spec_before
        self._initial_props = props_before
        self._initial_axes_flags = axes_flags_before
        self._pending_changes.clear()
        self._revision += 1

        payload = self._build_state_payload(include_spec=include_spec)
        payload.update(
            {
                "saved_files": saved_files,
                "sidecar_files": sidecar_files,
                "diagnostics": [d.to_dict() for d in plan.diagnostics],
                "diff": plan.to_preview_dict(),
            }
        )
        return (HTTPStatus.OK, payload)

    def _undo_last_save(
        self, *, include_spec: bool = False
    ) -> tuple[int, dict[str, Any]]:
        if any(bool(ch) for ch in self._pending_changes.values()):
            return (
                HTTPStatus.CONFLICT,
                {
                    "error": "Cannot undo last save while unsaved edits are pending; reset or save edits first.",
                    "conflict": True,
                },
            )
        if not self._undo_stack:
            return (HTTPStatus.BAD_REQUEST, {"error": "No saved changes to undo"})
        tx = self._undo_stack[-1]
        for entry in tx.file_entries:
            if (
                self._is_path_allowed(entry.path, allow_source=True, allow_sidecar=True)
                is None
            ):
                return (
                    HTTPStatus.FORBIDDEN,
                    {"error": f"Undo path is outside allowlist: {entry.path.name}"},
                )

        try:
            restored_files, new_baselines = restore_transactional_undo(tx.file_entries)
        except FileConflictError as exc:
            return (HTTPStatus.CONFLICT, {"error": str(exc), "conflict": True})
        except PermissionError as exc:
            return (HTTPStatus.FORBIDDEN, {"error": str(exc)})
        except TransactionalWriteError as exc:
            self._file_baselines.update(exc.refreshed_baselines)
            self._refresh_captured_snapshots(exc.refreshed_baselines)
            refresh_undo_identities(self._undo_stack, exc.refreshed_baselines)
            return (
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": f"Undo failed: {exc}"},
            )
        except OSError as exc:
            return (
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": f"Undo failed: {exc}"},
            )

        self._file_baselines.update(new_baselines)
        self._refresh_captured_snapshots(new_baselines)
        self._fig._restore_spec_json(
            tx.spec_before, axes_state_override=tx.axes_flags_before
        )
        sync_live_text_proxies(self._fig)
        tracked = self._tracked_map()
        for aid, prov in tx.provenance_before.items():
            if aid in tracked:
                tracked[aid].provenance = prov
        for aid, init_p in tx.initial_props_before.items():
            if aid in tracked:
                tracked[aid].initial_props = copy.deepcopy(init_p)
        for aid, props in tx.props_before.items():
            if aid in tracked:
                tracked[aid].props = copy.deepcopy(props)
        apply_sidecar_key_updates(tracked, tx.sidecar_keys_before)
        self._initial_spec_json = tx.reset_spec_before
        self._initial_props = copy.deepcopy(tx.reset_props_before)
        self._initial_axes_flags = copy.deepcopy(tx.reset_axes_flags_before)
        self._pending_changes.clear()
        # Pop ONLY after complete disk + figure + Reset baseline restoration succeeds.
        self._undo_stack.pop()
        refresh_undo_identities(self._undo_stack, new_baselines)
        self._revision += 1
        payload = self._build_state_payload(include_spec=include_spec)
        payload["restored_files"] = restored_files
        return (HTTPStatus.OK, payload)

    def _reload_from_script(
        self, *, include_spec: bool = False
    ) -> tuple[int, dict[str, Any]]:
        """Re-execute the primary allowlisted script in capture mode to pick up external edits."""
        if self._primary_script is None or not self._primary_script.is_file():
            return (
                HTTPStatus.OK,
                self._build_state_payload(include_spec=include_spec),
            )
        reloaded_fig = reload_script_into_figure(self._primary_script)
        if reloaded_fig is not None:
            self._fig = reloaded_fig
            capture_proxy_defaults(self._fig)
            ensure_tracked_artists_for_editor(self._fig)
            self._initial_spec_json = self._fig.to_json()
            self._initial_props = self._capture_all_props()
            self._initial_axes_flags = capture_axes_inversion_flags(self._fig)
            self._pending_changes.clear()
        for p in self._allowed_source_files | self._allowed_sidecar_files:
            try:
                bl = snapshot_file(p)
                self._file_baselines[p] = bl
                if p in self._allowed_source_files and bl.existed:
                    update_captured_file_snapshot(
                        self._fig, p, bl.raw_bytes, bl.dev_ino
                    )
            except (OSError, PermissionError) as exc:
                _LOGGER.debug("Reload baseline snapshot skipped for %s: %s", p, exc)
        self._revision += 1
        return (HTTPStatus.OK, self._build_state_payload(include_spec=include_spec))

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        return make_editor_request_handler(self)

    def start(self, *, open_browser: bool = False) -> EditorSession:
        """Start the loopback HTTP server in a daemon thread.

        Parameters
        ----------
        open_browser : bool, default False
            When ``True``, open the token-free launch URL in the default browser.

        Returns
        -------
        EditorSession
            ``self`` for chaining.
        """
        if self._server is not None:
            return self
        self._stop_event.clear()
        self._server = _LoopbackThreadingServer(
            (self._host, self._requested_port),
            self._make_handler(),
        )
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="plotato-editor-server",
            daemon=True,
        )
        self._thread.start()
        if open_browser:
            self._backend = "web"
            try:
                if not webbrowser.open(self.url):
                    raise RuntimeError(
                        f"Failed to launch web browser for interactive editor at {self.url}"
                    )
            except Exception:
                self.stop()
                raise
        return self

    def stop(self) -> None:
        """Shut down the loopback server, stop any attached GPUI child, and release the socket."""
        self._stop_event.set()
        proc = self._gpui_proc
        self._gpui_proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except (subprocess.TimeoutExpired, OSError) as exc:
                _LOGGER.debug("GPUI editor process terminate error: %s", exc)
                try:
                    proc.kill()
                except OSError as kexc:
                    _LOGGER.debug("GPUI editor process kill error: %s", kexc)
        srv = self._server
        self._server = None
        if srv is not None:
            try:
                srv.shutdown()
            except OSError as exc:
                _LOGGER.debug("Editor server shutdown socket error: %s", exc)
            try:
                srv.server_close()
            except OSError as exc:
                _LOGGER.debug("Editor server close socket error: %s", exc)
        thr = self._thread
        self._thread = None
        if thr is not None and thr is not threading.current_thread():
            thr.join(timeout=2.0)

    def wait(self) -> None:
        """Block until the editor server is shut down, the GPUI window closes, or ``Ctrl+C``."""
        try:
            while not self._stop_event.wait(timeout=0.2):
                if self._gpui_proc is not None and self._gpui_proc.poll() is not None:
                    self.stop()
                    break
        except KeyboardInterrupt:
            self.stop()

    def __enter__(self) -> EditorSession:
        return self.start(open_browser=False)

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()
