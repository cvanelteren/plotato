"""AST ratchet and runtime hygiene tests for Python exception handling in Plotato."""

from __future__ import annotations

import ast
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import plotato as plt
import pytest

_BROAD_EXCEPTION_NAMES: frozenset[str] = frozenset({"Exception", "BaseException"})
_BROAD_MARKER = "# plotato-broad-except:"
_MAX_AUDITED_BROAD_BOUNDARIES = 15
_HANDLE_IDENTIFIERS: frozenset[str] = frozenset(
    {"axes_bridge", "figure_bridge", "handle", "fig_handle"}
)


@dataclass(frozen=True)
class _ExceptionAudit:
    bare_excepts: list[str]
    silent_broad_excepts: list[str]
    broad_suppress_calls: list[str]
    silent_handle_catches: list[str]
    unannotated_broad_excepts: list[str]
    base_exception_non_reraises: list[str]
    audited_broad_boundaries: list[str]


def _broad_handler_kind(node_type: ast.expr | None) -> str | None:
    """Return ``'bare'``, ``'Exception'``, or ``'BaseException'`` if broad, else ``None``."""
    if node_type is None:
        return "bare"
    if isinstance(node_type, ast.Name) and node_type.id in _BROAD_EXCEPTION_NAMES:
        return node_type.id
    if isinstance(node_type, ast.Tuple):
        for elt in node_type.elts:
            if isinstance(elt, ast.Name) and elt.id in _BROAD_EXCEPTION_NAMES:
                return elt.id
    return None


def _is_silent_body(body: list[ast.stmt]) -> bool:
    """Return True if an ``except`` body is a silent no-op (``pass``/``continue``/``return None``/``...``)."""
    if len(body) != 1:
        return False
    stmt = body[0]
    if isinstance(stmt, (ast.Pass, ast.Continue)):
        return True
    if isinstance(stmt, ast.Return):
        return stmt.value is None or (
            isinstance(stmt.value, ast.Constant) and stmt.value.value is None
        )
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
        return stmt.value.value is Ellipsis
    return False


def _ends_with_bare_raise(body: list[ast.stmt]) -> bool:
    """Return True when the handler finishes with an unconditional bare ``raise``."""
    return bool(body) and isinstance(body[-1], ast.Raise) and body[-1].exc is None


def _try_body_uses_native_handle(try_node: ast.Try) -> bool:
    """Return True if ``try_node.body`` accesses ``._handle`` or a bridge helper."""
    wrapper = ast.Module(body=try_node.body, type_ignores=[])
    for child in ast.walk(wrapper):
        if isinstance(child, ast.Attribute) and child.attr == "_handle":
            return True
        if isinstance(child, ast.Name) and child.id in _HANDLE_IDENTIFIERS:
            return True
    return False


def _audit_source(source: str, label: str = "<string>") -> _ExceptionAudit:
    """Inspect a single Python source string for exception-handling hygiene violations."""
    lines = source.splitlines()
    tree = ast.parse(source, filename=label)

    bare_excepts: list[str] = []
    silent_broad_excepts: list[str] = []
    broad_suppress_calls: list[str] = []
    silent_handle_catches: list[str] = []
    unannotated_broad_excepts: list[str] = []
    base_exception_non_reraises: list[str] = []
    audited_broad_boundaries: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            uses_handle = _try_body_uses_native_handle(node)
            for handler in node.handlers:
                loc = f"{label}:{handler.lineno}"
                header = lines[handler.lineno - 1].strip()
                broad = _broad_handler_kind(handler.type)
                silent = _is_silent_body(handler.body)
                reraises = _ends_with_bare_raise(handler.body)

                if uses_handle and silent:
                    silent_handle_catches.append(f"{loc}: {header}")
                if uses_handle and broad is not None and not reraises:
                    silent_handle_catches.append(f"{loc}: {header}")

                if broad is None:
                    continue
                if broad == "bare":
                    bare_excepts.append(f"{loc}: {header}")
                    continue
                if silent:
                    silent_broad_excepts.append(f"{loc}: {header}")
                    continue
                if reraises:
                    continue
                if broad == "BaseException":
                    base_exception_non_reraises.append(f"{loc}: {header}")
                    continue
                marker_idx = header.find(_BROAD_MARKER)
                if (
                    marker_idx != -1
                    and header[marker_idx + len(_BROAD_MARKER) :].strip()
                ):
                    audited_broad_boundaries.append(f"{loc}: {header}")
                else:
                    unannotated_broad_excepts.append(f"{loc}: {header}")

        elif isinstance(node, ast.Call):
            fn = node.func
            is_suppress = (isinstance(fn, ast.Name) and fn.id == "suppress") or (
                isinstance(fn, ast.Attribute) and fn.attr == "suppress"
            )
            if is_suppress:
                for arg in node.args:
                    if isinstance(arg, ast.Name) and arg.id in _BROAD_EXCEPTION_NAMES:
                        header = lines[node.lineno - 1].strip()
                        broad_suppress_calls.append(f"{label}:{node.lineno}: {header}")

    return _ExceptionAudit(
        bare_excepts=bare_excepts,
        silent_broad_excepts=silent_broad_excepts,
        broad_suppress_calls=broad_suppress_calls,
        silent_handle_catches=silent_handle_catches,
        unannotated_broad_excepts=unannotated_broad_excepts,
        base_exception_non_reraises=base_exception_non_reraises,
        audited_broad_boundaries=audited_broad_boundaries,
    )


def _audit_package() -> _ExceptionAudit:
    """Run ``_audit_source`` across every ``.py`` file under ``python/plotato/``."""
    pkg_root = Path(plt.__file__).resolve().parent
    py_files = sorted(pkg_root.rglob("*.py"))
    assert py_files, f"Expected Python files under {pkg_root}"

    merged = _ExceptionAudit([], [], [], [], [], [], [])
    for path in py_files:
        rel = path.relative_to(pkg_root).as_posix()
        sub = _audit_source(path.read_text(encoding="utf-8"), label=rel)
        merged.bare_excepts.extend(sub.bare_excepts)
        merged.silent_broad_excepts.extend(sub.silent_broad_excepts)
        merged.broad_suppress_calls.extend(sub.broad_suppress_calls)
        merged.silent_handle_catches.extend(sub.silent_handle_catches)
        merged.unannotated_broad_excepts.extend(sub.unannotated_broad_excepts)
        merged.base_exception_non_reraises.extend(sub.base_exception_non_reraises)
        merged.audited_broad_boundaries.extend(sub.audited_broad_boundaries)
    return merged


def test_zero_bare_and_silent_broad_excepts_in_plotato() -> None:
    """Enforce zero bare ``except:``, zero silent ``except Exception:``, and zero ``suppress(Exception)``."""
    audit = _audit_package()
    assert not audit.bare_excepts, "Bare `except:` found:\n" + "\n".join(
        audit.bare_excepts
    )
    assert not audit.silent_broad_excepts, (
        "Silent broad `except Exception:` found:\n"
        + "\n".join(audit.silent_broad_excepts)
    )
    assert not audit.broad_suppress_calls, (
        "`contextlib.suppress(Exception)` found:\n"
        + "\n".join(audit.broad_suppress_calls)
    )


def test_zero_swallowed_excepts_in_plotato() -> None:
    """Enforce zero silent ``except`` handlers (``pass`` / ``continue`` / literal-only) across ``python/plotato/``."""
    pkg_root = Path(plt.__file__).resolve().parent
    swallowed: list[str] = []
    for path in sorted(pkg_root.rglob("*.py")):
        rel = path.relative_to(pkg_root).as_posix()
        source = path.read_text(encoding="utf-8")
        lines = source.splitlines()
        tree = ast.parse(source, filename=rel)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            if all(
                isinstance(stmt, (ast.Pass, ast.Continue))
                or (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant))
                for stmt in node.body
            ):
                header = lines[node.lineno - 1].strip()
                swallowed.append(f"{rel}:{node.lineno}: {header}")
    assert not swallowed, (
        "Swallowed `except` handlers found (log via `_LOGGER.debug(...)` or handle explicitly):\n"
        + "\n".join(swallowed)
    )


def test_zero_silent_native_handle_or_bridge_catches() -> None:
    """Enforce zero silent or broad exception catches around ``_handle`` / ``_bridge`` calls."""
    audit = _audit_package()
    assert not audit.silent_handle_catches, (
        "Silent or broad catch around native handle / bridge call found:\n"
        + "\n".join(audit.silent_handle_catches)
    )


def test_broad_except_boundaries_are_audited_and_bounded() -> None:
    """Every non-reraising broad catch must be explicitly justified and total <= 15."""
    audit = _audit_package()
    assert not audit.base_exception_non_reraises, (
        "Non-reraising `except BaseException:` found:\n"
        + "\n".join(audit.base_exception_non_reraises)
    )
    assert not audit.unannotated_broad_excepts, (
        "Unannotated broad `except Exception:` found (narrow exception type or add "
        f"`{_BROAD_MARKER} <reason>` with logging):\n"
        + "\n".join(audit.unannotated_broad_excepts)
    )
    assert len(audit.audited_broad_boundaries) <= _MAX_AUDITED_BROAD_BOUNDARIES, (
        f"Audited broad `except Exception:` count ({len(audit.audited_broad_boundaries)}) "
        f"exceeds budget ({_MAX_AUDITED_BROAD_BOUNDARIES}):\n"
        + "\n".join(audit.audited_broad_boundaries)
    )


def test_ast_ratchet_helpers_detect_all_violation_classes() -> None:
    """Verify the AST auditor catches regressions while allowing valid rollback & boundary patterns."""
    bad_sample = (
        "import contextlib\n"
        "def bad(self, ax):\n"
        "    try:\n"
        "        self._handle.layout_json()\n"
        "    except Exception:\n"
        "        pass\n"
        "    try:\n"
        "        axes_bridge(ax).spec_meta()\n"
        "    except ValueError:\n"
        "        return None\n"
        "    try:\n"
        "        int('x')\n"
        "    except:\n"
        "        return 0\n"
        "    try:\n"
        "        float('y')\n"
        "    except Exception:\n"
        "        return 0.0\n"
        "    with contextlib.suppress(Exception):\n"
        "        pass\n"
    )
    bad = _audit_source(bad_sample, label="bad.py")
    assert len(bad.bare_excepts) == 1
    assert len(bad.silent_broad_excepts) == 1
    assert len(bad.broad_suppress_calls) == 1
    assert len(bad.silent_handle_catches) >= 2
    assert len(bad.unannotated_broad_excepts) == 1

    good_sample = (
        "import logging\n"
        "_LOGGER = logging.getLogger('plotato')\n"
        "def good(self, cb):\n"
        "    try:\n"
        "        self._handle.layout_json()\n"
        "    except (AttributeError, RuntimeError, ValueError) as exc:\n"
        "        _LOGGER.debug('layout unavailable: %s', exc)\n"
        "    try:\n"
        "        cb()\n"
        "    except Exception:  # plotato-broad-except: user callback boundary\n"
        "        _LOGGER.debug('callback failed', exc_info=True)\n"
        "    try:\n"
        "        self._handle.to_json()\n"
        "    except BaseException:\n"
        "        cleanup()\n"
        "        raise\n"
    )
    good = _audit_source(good_sample, label="good.py")
    assert not good.bare_excepts
    assert not good.silent_broad_excepts
    assert not good.broad_suppress_calls
    assert not good.silent_handle_catches
    assert not good.unannotated_broad_excepts
    assert not good.base_exception_non_reraises
    assert len(good.audited_broad_boundaries) == 1


def test_native_handle_probe_logs_debug_and_does_not_swallow_bugs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Native handle probes log DEBUG on expected errors and let unexpected bugs propagate."""
    fig, ax = plt.subplots()
    orig_handle = fig._handle

    class _FailingLayoutHandle:
        def __init__(self, exc_to_raise: Exception) -> None:
            self._exc = exc_to_raise

        def layout_json(self) -> str:
            raise self._exc

    fig_any: Any = fig
    ax_any: Any = ax
    try:
        ax_any._handle = _FailingLayoutHandle(RuntimeError("synthetic layout error"))
        fig_any._handle = ax_any._handle
        with caplog.at_level(logging.DEBUG, logger="plotato"):
            size = ax._get_size_inches()
        assert size == (4.0, 3.0)
        assert any("layout" in rec.getMessage().lower() for rec in caplog.records)

        ax_any._handle = _FailingLayoutHandle(ZeroDivisionError("unexpected bug"))
        fig_any._handle = ax_any._handle
        with pytest.raises(ZeroDivisionError, match="unexpected bug"):
            ax._get_size_inches()
    finally:
        fig_any._handle = orig_handle
        ax_any._handle = orig_handle
