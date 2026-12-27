#!/usr/bin/env python3
"""Full-signature C99 ABI header drift guard for Plotato.

Verifies 100% exact signature parity between:
1. Every `pub [unsafe] extern "C" fn plotato_*` exported in `crates/plotato-ffi/src/**/*.rs`
   (excluding `tests.rs`, `*_tests.rs`, and `#[cfg(test)]` blocks).
2. Every `plotato_*` declaration in `include/plotato.h` (exact function name,
   canonical C99 return type, parameter count, and EVERY parameter's canonical
   C99 type including `const` qualifiers and pointer depth).
3. Byte-for-byte identity between `include/plotato.h` and `r/src/plotato.h`.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Canonical mapping from Rust FFI scalar/struct types to C99 types.
_RUST_SCALAR_TO_C99: dict[str, str] = {
    "()": "void",
    "c_void": "void",
    "c_char": "char",
    "c_schar": "signed char",
    "c_uchar": "unsigned char",
    "c_short": "short",
    "c_ushort": "unsigned short",
    "c_int": "int",
    "c_uint": "unsigned int",
    "c_long": "long",
    "c_ulong": "unsigned long",
    "bool": "bool",
    "f32": "float",
    "f64": "double",
    "i8": "int8_t",
    "i16": "int16_t",
    "i32": "int32_t",
    "i64": "int64_t",
    "u8": "uint8_t",
    "u16": "uint16_t",
    "u32": "uint32_t",
    "u64": "uint64_t",
    "usize": "size_t",
    "isize": "ptrdiff_t",
}

_RUST_EXTERN_FN_RE = re.compile(
    r"\bpub\s+(?:unsafe\s+)?extern\s+\"C\"\s+fn\s+(plotato_[A-Za-z0-9_]+)\s*\(",
    re.MULTILINE,
)

_C_DECL_RE = re.compile(
    r"([A-Za-z_][A-Za-z0-9_\s\*]*?)\b(plotato_[A-Za-z0-9_]+)\s*\(([^;{}]*?)\)\s*;",
    re.DOTALL,
)


@dataclass(frozen=True)
class FfiSignature:
    """Normalized C99 function signature."""

    name: str
    return_type: str
    param_types: tuple[str, ...]
    source: str

    def format_c(self) -> str:
        params = ", ".join(self.param_types) if self.param_types else "void"
        sep = "" if self.return_type.endswith("*") else " "
        return f"{self.return_type}{sep}{self.name}({params})"


@dataclass(frozen=True)
class FfiCheckReport:
    """Result of validating Rust FFI exports against C99 headers."""

    rust_count: int
    header_count: int
    r_header_identical: bool
    errors: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def strip_c_and_rust_comments(src: str) -> str:
    """Remove `//` and `/* ... */` comments while preserving string literals and newlines."""
    out: list[str] = []
    i = 0
    n = len(src)
    in_str: str | None = None
    while i < n:
        ch = src[i]
        if in_str is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch == '"':
            in_str = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            depth = 1
            while i < n and depth > 0:
                if src[i] == "\n":
                    out.append("\n")
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    i += 2
                    continue
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def strip_cfg_test_blocks(src: str) -> str:
    """Strip `#[cfg(test)]` items (modules/functions/impls) from Rust source."""
    out: list[str] = []
    pos = 0
    n = len(src)
    pat = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")
    while pos < n:
        m = pat.search(src, pos)
        if not m:
            out.append(src[pos:])
            break
        out.append(src[pos : m.start()])
        i = m.end()
        # Advance past subsequent attributes and the item header until `{` or `;`.
        in_str = False
        while i < n:
            ch = src[i]
            if in_str:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == '"':
                    in_str = False
                i += 1
                continue
            if ch == '"':
                in_str = True
                i += 1
                continue
            if ch == ";":
                i += 1
                break
            if ch == "{":
                depth = 1
                i += 1
                while i < n and depth > 0:
                    c2 = src[i]
                    if in_str:
                        if c2 == "\\" and i + 1 < n:
                            i += 2
                            continue
                        if c2 == '"':
                            in_str = False
                        i += 1
                        continue
                    if c2 == '"':
                        in_str = True
                    elif c2 == "{":
                        depth += 1
                    elif c2 == "}":
                        depth -= 1
                    i += 1
                break
            i += 1
        pos = i
    return "".join(out)


def _format_canonical_c_type(base: str, base_const: bool, ptrs: list[bool]) -> str:
    """Format canonical C99 type from `(base, base_const, [ptr_is_const_outermost...])`.

    `ptrs` lists pointer indirections from innermost (closest to base) to
    outermost. Each boolean indicates whether that `*` itself is `const`-qualified
    (e.g., `const char *const *` has `base='char', base_const=True, ptrs=[True, False]`).
    """
    prefix = f"const {base}" if base_const else base
    if not ptrs:
        return prefix
    parts = [prefix, " "]
    for idx, is_const_ptr in enumerate(ptrs):
        parts.append("*const " if is_const_ptr else "*")
        if idx == len(ptrs) - 1 and parts[-1].endswith(" "):
            parts[-1] = parts[-1].rstrip()
    return "".join(parts)


def rust_type_to_c99(rust_ty: str) -> str:
    """Map a Rust FFI parameter or return type string to its canonical C99 type."""
    ty = " ".join(rust_ty.strip().split())
    if not ty or ty == "()":
        return "void"

    # Peel pointer prefixes from outermost to innermost.
    # `*const T` -> outer pointer is non-const pointer to const T.
    # `*const *const T` -> pointer to (const pointer to const T) = `const C(T) *const *`.
    qualifiers_outer_to_inner: list[bool] = []
    cur = ty
    while True:
        if cur.startswith("*const "):
            qualifiers_outer_to_inner.append(True)
            cur = cur[len("*const ") :].strip()
        elif cur.startswith("*mut "):
            qualifiers_outer_to_inner.append(False)
            cur = cur[len("*mut ") :].strip()
        else:
            break

    # Strip Rust module path prefixes like `std::ffi::c_char` or `core::ffi::c_void`.
    if "::" in cur:
        cur = cur.rsplit("::", 1)[-1]

    if cur in _RUST_SCALAR_TO_C99:
        base = _RUST_SCALAR_TO_C99[cur]
    elif re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", cur):
        base = cur
    else:
        raise ValueError(f"Unsupported Rust FFI type: {rust_ty!r}")

    if not qualifiers_outer_to_inner:
        return base

    # Innermost `*const`/`*mut` qualifies the pointee base type;
    # every subsequent outer `*const`/`*mut` qualifies the previous pointer level.
    inner_to_outer = list(reversed(qualifiers_outer_to_inner))
    base_const = inner_to_outer[0]
    ptrs = list(inner_to_outer[1:])
    # Outermost pointer value passed by value is never itself const in C99 ABI.
    ptrs.append(False)
    return _format_canonical_c_type(base, base_const, ptrs)


def normalize_c_type(c_decl: str, *, is_param: bool = False) -> str:
    """Normalize a C99 type or parameter declaration to canonical C99 type form.

    Examples
    --------
    - ``"const double *x"`` -> ``"const double *"``
    - ``"double const *x"`` -> ``"const double *"``
    - ``"const char *const *labels"`` -> ``"const char *const *"``
    - ``"PlotatoFigure * fig"`` -> ``"PlotatoFigure *"``
    - ``"size_t n"`` -> ``"size_t"``
    """
    raw = " ".join(c_decl.strip().split())
    if not raw:
        raise ValueError("Empty C type declaration")

    # Tokenize identifiers and `*`.
    tokens = re.findall(r"\*|[A-Za-z_][A-Za-z0-9_]*", raw)
    if not tokens:
        raise ValueError(f"Could not tokenize C declaration: {c_decl!r}")

    # Drop storage/specifier keywords that do not alter ABI representation.
    tokens = [
        t for t in tokens if t not in ("struct", "enum", "union", "restrict", "extern")
    ]

    # Split on `*` into segments: seg[0] is base type (+ qualifiers),
    # seg[1:] are qualifiers (and possibly trailing parameter name) after each `*`.
    segments: list[list[str]] = [[]]
    for tok in tokens:
        if tok == "*":
            segments.append([])
        else:
            segments[-1].append(tok)

    _C_TYPE_KEYWORDS = {
        "void",
        "bool",
        "char",
        "short",
        "int",
        "long",
        "float",
        "double",
        "signed",
        "unsigned",
        "const",
        "volatile",
        "size_t",
        "ptrdiff_t",
        "int8_t",
        "int16_t",
        "int32_t",
        "int64_t",
        "uint8_t",
        "uint16_t",
        "uint32_t",
        "uint64_t",
    }

    if is_param:
        last_seg = segments[-1]
        if len(segments) > 1:
            # After the final `*`, anything other than `const`/`volatile` is the parameter name.
            if last_seg and last_seg[-1] not in ("const", "volatile"):
                last_seg = last_seg[:-1]
                segments[-1] = last_seg
        else:
            # Non-pointer parameter: strip trailing parameter name if > 1 non-qualifier token
            # (handles multi-word types like `unsigned int n` vs bare `unsigned int`).
            non_qual = [t for t in last_seg if t not in ("const", "volatile")]
            if len(non_qual) >= 2 and last_seg[-1] not in _C_TYPE_KEYWORDS:
                last_seg = last_seg[:-1]
                segments[-1] = last_seg

    base_tokens = segments[0]
    base_const = "const" in base_tokens
    base_words = [t for t in base_tokens if t not in ("const", "volatile")]
    if not base_words:
        raise ValueError(f"Missing base type in C declaration: {c_decl!r}")
    base = " ".join(base_words)

    if len(segments) == 1:
        # Top-level const on by-value scalar parameter does not affect C ABI.
        if is_param:
            return base
        return f"const {base}" if base_const else base

    ptrs: list[bool] = []
    for idx, seg in enumerate(segments[1:]):
        is_outermost = idx == len(segments) - 2
        is_const = "const" in seg
        if is_outermost and is_param:
            # Top-level `T *const p` is ABI-identical to `T *p` in C99.
            is_const = False
        ptrs.append(is_const)

    return _format_canonical_c_type(base, base_const, ptrs)


def _extract_balanced_parens(src: str, open_idx: int) -> tuple[str, int]:
    """Return `(inner_text, index_after_close_paren)` starting at `(`."""
    depth = 1
    i = open_idx + 1
    n = len(src)
    while i < n and depth > 0:
        ch = src[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return src[open_idx + 1 : i], i + 1
        i += 1
    raise ValueError("Unbalanced parentheses in signature")


def parse_rust_ffi_signatures(
    ffi_src_dir: Path, repo_root: Path | None = None
) -> tuple[dict[str, FfiSignature], list[str]]:
    """Parse every `pub [unsafe] extern \"C\" fn plotato_*` under `ffi_src_dir`."""
    sigs: dict[str, FfiSignature] = {}
    errors: list[str] = []
    root = repo_root or ffi_src_dir

    for path in sorted(ffi_src_dir.rglob("*.rs")):
        if path.name == "tests.rs" or path.name.endswith("_tests.rs"):
            continue
        if "tests" in path.relative_to(ffi_src_dir).parts[:-1]:
            continue
        rel = (
            path.relative_to(root).as_posix()
            if path.is_relative_to(root)
            else path.as_posix()
        )
        raw = path.read_text(encoding="utf-8")
        cleaned = strip_cfg_test_blocks(strip_c_and_rust_comments(raw))

        for m in _RUST_EXTERN_FN_RE.finditer(cleaned):
            name = m.group(1)
            open_paren = m.end() - 1
            try:
                params_raw, after_paren = _extract_balanced_parens(cleaned, open_paren)
            except ValueError as exc:
                errors.append(f"{rel}: {name}: {exc}")
                continue

            brace_idx = cleaned.find("{", after_paren)
            if brace_idx == -1:
                errors.append(f"{rel}: {name}: missing function body `{{`")
                continue
            ret_chunk = cleaned[after_paren:brace_idx].strip()
            if ret_chunk.startswith("->"):
                ret_rust = ret_chunk[2:].strip()
            else:
                ret_rust = "()"

            try:
                ret_c = rust_type_to_c99(ret_rust)
            except ValueError as exc:
                errors.append(f"{rel}: {name}: return type error: {exc}")
                continue

            param_types: list[str] = []
            parse_failed = False
            if params_raw.strip():
                for idx, raw_param in enumerate(params_raw.split(",")):
                    part = raw_param.strip()
                    if not part:
                        continue
                    if ":" not in part:
                        errors.append(
                            f"{rel}: {name}: param {idx} missing `:` in {part!r}"
                        )
                        parse_failed = True
                        continue
                    _, rust_ty = part.split(":", 1)
                    try:
                        param_types.append(rust_type_to_c99(rust_ty))
                    except ValueError as exc:
                        errors.append(f"{rel}: {name}: param {idx}: {exc}")
                        parse_failed = True
            if parse_failed:
                continue

            if name in sigs:
                errors.append(
                    f'Duplicate Rust extern "C" definition for `{name}` '
                    f"in {sigs[name].source} and {rel}"
                )
                continue
            sigs[name] = FfiSignature(
                name=name,
                return_type=ret_c,
                param_types=tuple(param_types),
                source=rel,
            )

    return sigs, errors


def parse_c_header_signatures(
    header_path: Path, repo_root: Path | None = None
) -> tuple[dict[str, FfiSignature], list[str]]:
    """Parse every `plotato_*` C99 function declaration in `header_path`."""
    sigs: dict[str, FfiSignature] = {}
    errors: list[str] = []
    root = repo_root or header_path.parent
    rel = (
        header_path.relative_to(root).as_posix()
        if header_path.is_relative_to(root)
        else header_path.as_posix()
    )

    raw = header_path.read_text(encoding="utf-8")
    cleaned = strip_c_and_rust_comments(raw)
    # Strip preprocessor directives so `#ifdef` / `#include` tokens never bleed into return types.
    cleaned = re.sub(r"(?m)^\s*#[^\n]*$", "", cleaned)
    # Strip `extern "C" {` wrapper tokens.
    cleaned = re.sub(r'extern\s+"C"\s*\{', "", cleaned)

    for m in _C_DECL_RE.finditer(cleaned):
        ret_raw = m.group(1).strip()
        name = m.group(2).strip()
        params_raw = m.group(3).strip()

        # Skip typedefs or struct fields if any accidentally match.
        if ret_raw.startswith("typedef "):
            continue

        try:
            ret_c = normalize_c_type(ret_raw, is_param=False)
        except ValueError as exc:
            errors.append(f"{rel}: {name}: return type error: {exc}")
            continue

        param_types: list[str] = []
        parse_failed = False
        if params_raw and params_raw != "void":
            for idx, raw_param in enumerate(params_raw.split(",")):
                part = raw_param.strip()
                if not part:
                    continue
                try:
                    param_types.append(normalize_c_type(part, is_param=True))
                except ValueError as exc:
                    errors.append(f"{rel}: {name}: param {idx}: {exc}")
                    parse_failed = True
        if parse_failed:
            continue

        if name in sigs:
            errors.append(f"Duplicate C declaration for `{name}` in {rel}")
            continue
        sigs[name] = FfiSignature(
            name=name,
            return_type=ret_c,
            param_types=tuple(param_types),
            source=rel,
        )

    return sigs, errors


def check_ffi_header(repo_root: Path = REPO_ROOT) -> FfiCheckReport:
    """Run full-signature Rust FFI <-> C99 header parity and R header identity checks."""
    ffi_src_dir = repo_root / "crates" / "plotato-ffi" / "src"
    include_header = repo_root / "include" / "plotato.h"
    r_header = repo_root / "r" / "src" / "plotato.h"

    errors: list[str] = []
    if not ffi_src_dir.is_dir():
        errors.append(f"Missing Rust FFI directory: {ffi_src_dir}")
        return FfiCheckReport(0, 0, False, tuple(errors))
    if not include_header.is_file():
        errors.append(f"Missing C99 header: {include_header}")
        return FfiCheckReport(0, 0, False, tuple(errors))

    rust_sigs, rust_errs = parse_rust_ffi_signatures(ffi_src_dir, repo_root=repo_root)
    header_sigs, header_errs = parse_c_header_signatures(
        include_header, repo_root=repo_root
    )
    errors.extend(rust_errs)
    errors.extend(header_errs)

    missing_in_header = sorted(set(rust_sigs) - set(header_sigs))
    extra_in_header = sorted(set(header_sigs) - set(rust_sigs))
    for name in missing_in_header:
        errors.append(
            f"Missing in include/plotato.h: `{name}` "
            f"(exported in {rust_sigs[name].source} as `{rust_sigs[name].format_c()}`)"
        )
    for name in extra_in_header:
        errors.append(
            f"Stale declaration in include/plotato.h: `{name}` "
            f"(not exported in crates/plotato-ffi/src)"
        )

    for name in sorted(set(rust_sigs) & set(header_sigs)):
        rs = rust_sigs[name]
        ch = header_sigs[name]
        if rs.return_type != ch.return_type:
            errors.append(
                f"Return type mismatch for `{name}` ({rs.source}): "
                f"Rust expects `{rs.return_type}`, include/plotato.h has `{ch.return_type}`"
            )
        if len(rs.param_types) != len(ch.param_types):
            errors.append(
                f"Parameter count mismatch for `{name}` ({rs.source}): "
                f"Rust has {len(rs.param_types)} params ({rs.param_types}), "
                f"include/plotato.h has {len(ch.param_types)} params ({ch.param_types})"
            )
            continue
        for idx, (rt, ct) in enumerate(zip(rs.param_types, ch.param_types)):
            if rt != ct:
                errors.append(
                    f"Parameter {idx} type mismatch for `{name}` ({rs.source}): "
                    f"Rust expects `{rt}`, include/plotato.h has `{ct}`"
                )

    r_identical = False
    if not r_header.is_file():
        errors.append(f"Missing mirrored R header: {r_header}")
    else:
        inc_bytes = include_header.read_bytes()
        r_bytes = r_header.read_bytes()
        if inc_bytes == r_bytes:
            r_identical = True
        else:
            diff = list(
                difflib.unified_diff(
                    inc_bytes.decode("utf-8", errors="replace").splitlines(),
                    r_bytes.decode("utf-8", errors="replace").splitlines(),
                    fromfile="include/plotato.h",
                    tofile="r/src/plotato.h",
                    n=2,
                )
            )
            preview = "\n".join(diff[:20])
            errors.append(
                "Header drift: `include/plotato.h` and `r/src/plotato.h` are not byte-identical.\n"
                f"{preview}"
            )

    return FfiCheckReport(
        rust_count=len(rust_sigs),
        header_count=len(header_sigs),
        r_header_identical=r_identical,
        errors=tuple(errors),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify exact C99 ABI signature parity between crates/plotato-ffi, include/plotato.h, and r/src/plotato.h."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (default: auto-detected).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit machine-readable JSON report.",
    )
    args = parser.parse_args(argv)

    t0 = time.monotonic()
    report = check_ffi_header(args.repo_root)
    elapsed = time.monotonic() - t0

    if args.emit_json:
        print(
            json.dumps(
                {
                    "ok": report.ok,
                    "elapsed_s": round(elapsed, 4),
                    "rust_exports": report.rust_count,
                    "header_declarations": report.header_count,
                    "r_header_identical": report.r_header_identical,
                    "error_count": len(report.errors),
                    "errors": list(report.errors),
                },
                indent=2,
            )
        )
        return 0 if report.ok else 1

    if not report.ok:
        print(
            f"FFI header guard FAILED ({len(report.errors)} issue(s) in {elapsed:.2f}s; "
            f"Rust={report.rust_count}, Header={report.header_count}):",
            file=sys.stderr,
        )
        for err in report.errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"FFI header guard PASSED in {elapsed:.2f}s: "
        f"{report.rust_count}/{report.header_count} C99 signatures verified "
        f"(include/plotato.h == r/src/plotato.h byte-identical)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
