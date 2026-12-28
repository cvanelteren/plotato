#!/usr/bin/env python3
"""Deterministic v0.9 engineering scorecard and regression warning gate.

Pure standard library, no compiled extension, no network, no GPU.

Debt metrics score ``10 * max(0, 1 - x / (2 * ref))`` where ``ref`` is the value
measured at v0.8.0, so v0.8.0 scores 5.0 and zero debt scores 10.0. Checklists
score ``10 * passed / total``. A dimension is the plain mean of its metrics.

Hard invariants exit 1. Everything else only emits ``::warning`` annotations.
"""

from __future__ import annotations

import argparse
import ast
import json
import multiprocessing
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

SCRIPTS = Path(__file__).resolve().parent
BASELINE = ".github/scorecard_baseline.json"
DUP_WINDOW = 50  # tokens
DIM_DROP = 0.1
MAX_ANNOTATIONS = 9  # GitHub shows at most 10 warnings per step
DIMS = {
    "D1 Correctness, CI, typing": (
        "py_any",
        "pyi_any",
        "pyright_errors",
        "py_swallowed_excepts",
        "rust_unwrap_expect",
        "ci_gates",
    ),
    "D2 Modularity": (
        "files_over_800",
        "loc_in_files_over_800",
        "max_function_loc",
        "functions_over_650",
        "max_js_loc",
        "rust_allow_attrs",
    ),
    "D3 Backend DRY": (
        "backend_dup_ratio",
        "backend_identical_fn_loc",
        "series_arm_copies",
    ),
    "D4 Extensibility": ("extensibility_checks",),
}
CHECKLISTS = {"ci_gates", "extensibility_checks"}
INFO = ("eager_import_modules",)  # warned on, not scored
TOLERANCE = {"backend_dup_ratio": 0.002}
BACKENDS = {
    "svg": "crates/plotato-export-svg/src",
    "pdf": "crates/plotato-export-pdf/src",
    "typst": "crates/plotato-export-typst/src",
    "cpu": "crates/plotato-render-wgpu/src/cpu_direct",
    "wgpu": "crates/plotato-render-wgpu/src",
}
# gate -> (regex in ci.yml, regex in tests/python that runs it on the repo)
GATES = {
    "docstrings": (r"check_docstrings\.py", None),
    "docstring examples": (r"check_docstrings\.py.*--run-examples", None),
    "API parity": (r"check_api_parity\.py", None),
    "file sizes": (r"check_file_sizes\.py", r"def test_file_size_guard_passes_on_repo"),
    "C99 header": (r"check_ffi_header\.py", r"def test_ffi_header_passes_on_repo"),
    "stub freshness": (r"generate_pyi_stub\.py\s+--check", None),
    "pyright ratchet": (r"check_typing\.py", None),
    "clippy": (r"cargo clippy", None),
    "exception hygiene": (None, r"def test_zero_bare_and_silent_broad_excepts"),
    "handle boundary": (None, r"def test_zero_direct_handle_access"),
}
_LEX = re.compile(
    r"//[^\n]*|/\*.*?\*/|b?r(#*)\".*?\"\1|b?\"(?:\\.|[^\"\\])*\""
    r"|b?'(?:\\[^\n]{1,8}?|[^\\'\n])'",
    re.S,
)


def blank(src: str) -> str:
    """Blank Rust comments and literals, preserving line numbers."""
    return _LEX.sub(lambda m: "\n" * m.group(0).count("\n") + " ", src)


def rust_functions(code: str):
    """Yield ``(name, start_line, loc, body)`` from blanked Rust source."""
    for m in re.finditer(r"\bfn\s+(\w+)", code):
        depth, start = 0, None
        for t in re.finditer(r"[()\[\]{};]", code[m.end() :]):
            c = t.group(0)
            if start is None:
                if c == ";" and depth == 0:
                    break
                if c == "{" and depth == 0:
                    start, depth = m.end() + t.start(), 1
                    continue
                depth += (c in "([") - (c in ")]")
            elif c in "{}":
                depth += 1 if c == "{" else -1
                if depth == 0:
                    end = m.end() + t.end()
                    yield (
                        m.group(1),
                        code.count("\n", 0, m.start()) + 1,
                        code.count("\n", m.start(), end) + 1,
                        code[start:end],
                    )
                    break


def any_count(nodes: list[ast.AST]) -> int:
    """Count AST ``Any`` references."""
    return sum(
        (type(n) is ast.Name and n.id == "Any")
        or (type(n) is ast.Attribute and n.attr == "Any")
        for n in nodes
    )


def is_silent(body: list[ast.stmt]) -> bool:
    """Return ``True`` when every statement in ``body`` is ``pass``, ``continue``, or a constant."""
    return all(
        isinstance(s, (ast.Pass, ast.Continue))
        or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
        for s in body
    )


def swallows(n: ast.ExceptHandler) -> tuple[bool, bool]:
    """Return ``(handler is silent, handler is bare or silent and broad)``."""
    elts = n.type.elts if isinstance(n.type, ast.Tuple) else [n.type]
    broad = any(getattr(e, "id", "") in ("Exception", "BaseException") for e in elts)
    quiet = is_silent(n.body)
    return quiet, n.type is None or (broad and quiet)


def unwrap_count(code: str) -> int:
    """Count ``.unwrap()`` and ``.expect(`` calls in blanked Rust code."""
    return len(re.findall(r"\.unwrap\(\)|\.expect\(", code))


def git(root: Path, *args: str) -> str | None:
    """Run a git subcommand in ``root``, returning stdout or ``None`` on failure."""
    out = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=False
    )
    return out.stdout if out.returncode == 0 else None


def eager_modules(trees: dict[str, ast.Module], packages: set[str]) -> int:
    """Count package modules imported at module level from ``plotato``."""
    seen: set[str] = set()
    todo = ["plotato"]
    while todo:
        mod = todo.pop()
        if mod in seen or mod not in trees:
            continue
        seen.add(mod)
        stack = list(trees[mod].body)
        while stack:
            n = stack.pop()
            if isinstance(n, ast.ImportFrom):
                parts = mod.split(".") if mod in packages else mod.split(".")[:-1]
                pre = parts[: len(parts) - n.level + 1] if n.level else []
                base = ".".join(pre + ([n.module] if n.module else []))
                todo += [base] + [f"{base}.{a.name}" for a in n.names]
            elif isinstance(n, ast.Import):
                todo += [a.name for a in n.names]
            elif isinstance(n, ast.If):
                stack += n.orelse
                if "TYPE_CHECKING" not in ast.dump(n.test):
                    stack += n.body
            elif isinstance(n, ast.Try):
                stack += n.body + n.orelse + n.finalbody
    return len(seen)


def measure(root: Path, base_ref: str | None = None):
    """Return ``(metrics, invariants, checklist detail, per-file counts)``."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    import check_docstrings as cd
    import check_ffi_header as ch
    import check_file_sizes as cf

    met: dict[str, float] = {}
    inv: dict[str, list[str]] = {}
    per: dict[str, dict[str, int]] = {"py_any": {}, "rust_unwrap_expect": {}}
    count: Counter[str] = Counter()
    funcs: list[tuple[int, str, int]] = []

    def read(rel: str) -> str:
        p = root / rel
        return p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""

    pool: ProcessPoolExecutor | None = None
    docs_future = None
    if (
        sys.platform == "linux"
        and "fork" in multiprocessing.get_all_start_methods()
        and threading.active_count() == 1
    ):
        pool = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("fork"))
        docs_future = pool.submit(cd.collect_all_violations, root)

    try:
        # Python AST pass
        trees: dict[str, ast.Module] = {}
        packages: set[str] = set()
        silent: list[str] = []
        handles: list[str] = []
        owners = {"_bridge.py", "figure.py", "axes.py", "_layers3d.py"}
        pkg = root / "python/plotato"
        py_files = sorted(pkg.rglob("*.py")) if pkg.is_dir() else []
        pyi_path = pkg / "_plotato.pyi"
        if pyi_path.is_file():
            py_files = [*py_files, pyi_path]
        met["pyi_any"] = 0
        for p in py_files:
            rel = p.relative_to(root).as_posix()
            tree = ast.parse(p.read_text("utf-8"))
            nodes = list(ast.walk(tree))
            any_n = any_count(nodes)
            if p.suffix == ".pyi":
                met["pyi_any"] = any_n
                continue
            count["py_any"] += any_n
            per["py_any"][rel] = any_n
            name = ".".join(p.relative_to(root / "python").with_suffix("").parts)
            if p.name == "__init__.py":
                name = name.removesuffix(".__init__")
                packages.add(name)
            trees[name] = tree
            sub = p.relative_to(pkg).as_posix()
            core = sub in owners or (
                "/" not in sub and sub.startswith(("_axes_", "_figure_"))
            )
            for n in nodes:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    end_ln = n.end_lineno if n.end_lineno is not None else n.lineno
                    funcs.append((end_ln - n.lineno + 1, rel, n.lineno))
                elif isinstance(n, ast.ExceptHandler):
                    quiet, bad = swallows(n)
                    count["py_swallowed_excepts"] += quiet
                    if bad:
                        silent.append(f"{rel}:{n.lineno}")
                elif isinstance(n, ast.Attribute) and n.attr == "_handle" and not core:
                    handles.append(f"{rel}:{n.lineno}")
        met["py_any"] = count["py_any"]
        met["py_swallowed_excepts"] = count["py_swallowed_excepts"]
        met["eager_import_modules"] = eager_modules(trees, packages)
        inv["no bare or silent broad except"] = silent
        inv["no domain ._handle access"] = handles
        typing_data = json.loads(read(".github/typing_baseline.json") or "{}")
        met["pyright_errors"] = typing_data.get("counts", {}).get("total", 2003)

        # Rust pass
        bodies: dict[str, list[int]] = defaultdict(list)
        arms: dict[str, set[str]] = defaultdict(set)
        streams: dict[tuple[str, str], list[tuple[str, int]]] = {}
        for p in cf.iter_scoped_production_files(root):
            if p.suffix != ".rs":
                continue
            rel = p.relative_to(root).as_posix()
            code = cf.strip_rust_cfg_test_lines(blank(p.read_text("utf-8")))
            per["rust_unwrap_expect"][rel] = unwrap_count(code)
            count["allow"] += len(re.findall(r"#!?\[allow\(", code))
            backend = next(
                (
                    b
                    for b in ("svg", "pdf", "typst", "cpu", "wgpu")
                    if rel.startswith(BACKENDS[b] + "/")
                ),
                None,
            )
            for _, line, loc, body in rust_functions(code):
                funcs.append((loc, rel, line))
                if backend and body.count("\n") >= 7:
                    bodies[" ".join(body.split())].append(body.count("\n") + 1)
            if backend:
                for v in re.findall(r"\bSeriesSpec::(\w+)", code):
                    if backend != "typst":  # Typst embeds the SVG series output
                        arms[v].add(backend)
                streams[(backend, rel)] = [
                    (t, i)
                    for i, line in enumerate(code.splitlines())
                    if not re.match(r"\s*(pub(\(.*?\))?\s+)?use ", line)
                    for t in re.findall(r"[A-Za-z_]\w*|\d[\w.]*|\S", line)
                ]
        met["rust_unwrap_expect"] = sum(per["rust_unwrap_expect"].values())
        met["rust_allow_attrs"] = count["allow"]
        ids: dict[str, int] = {}
        owner: dict[int, str | None] = {}  # window hash -> backend, None when shared
        grams: dict[tuple[str, str], list[int]] = {}
        mod, mul = (1 << 61) - 1, 1_000_003
        top = pow(mul, DUP_WINDOW, mod)
        for key, toks in streams.items():
            nums = [ids.setdefault(t, len(ids) + 1) for t, _ in toks]
            h, out = 0, []
            for i, v in enumerate(nums):
                h = h * mul + v
                if i >= DUP_WINDOW:
                    h -= nums[i - DUP_WINDOW] * top
                h %= mod
                if i >= DUP_WINDOW - 1:
                    out.append(h)
            grams[key] = out
            backend = key[0]
            for h in set(out):
                if owner.setdefault(h, backend) != backend:
                    owner[h] = None
        total = dup = 0
        for key, toks in streams.items():
            total += len({ln for _, ln in toks})
            marked: set[int] = set()
            done = 0
            for i, h in enumerate(grams[key]):
                if owner[h] is None:
                    marked.update(ln for _, ln in toks[max(i, done) : i + DUP_WINDOW])
                    done = i + DUP_WINDOW
            dup += len(marked)
        met["backend_dup_ratio"] = round(dup / max(total, 1), 4)
        met["backend_identical_fn_loc"] = sum(sum(v) - v[0] for v in bodies.values())
        met["series_arm_copies"] = sum(max(len(v) - 1, 0) for v in arms.values())

        # Sizes
        sizes = cf.measure_all_production_files(root)
        over = {k: v for k, v in sizes.items() if v > 800}
        met["files_over_800"] = len(over)
        met["loc_in_files_over_800"] = sum(over.values())
        met["max_js_loc"] = max(
            (v for k, v in sizes.items() if k.endswith(".js")), default=0
        )
        funcs.sort(reverse=True)
        met["max_function_loc"] = funcs[0][0] if funcs else 0
        met["functions_over_650"] = sum(f[0] > 650 for f in funcs)
        size_file = (
            ".github/file_size_baseline.json"  # base copy: a PR cannot raise its cap
        )
        base_caps = git(root, "show", f"{base_ref}:{size_file}") if base_ref else None
        caps = json.loads(base_caps or read(size_file) or "{}").get("files", {})
        inv["no new or grown file over 800 LOC"] = [
            f"{k}: {v} > {caps.get(k, 800)}"
            for k, v in over.items()
            if v > caps.get(k, 800)
        ]

        # Stub names (full signatures need the built wheel: generate_pyi_stub.py --check)
        pyo3_dir = root / "crates/plotato-py/src"
        rust = (
            "\n".join(
                cf.strip_rust_cfg_test_lines(p.read_text("utf-8"))
                for p in sorted(pyo3_dir.rglob("*.rs"))
                if not cf.is_excluded_path(p.relative_to(root).as_posix())
            )
            if pyo3_dir.is_dir()
            else ""
        )
        exposed = {
            alias or fn.removeprefix("r#")
            for alias, fn in re.findall(
                r"#\[pyfunction[^\]]*\]\s*(?:#\[pyo3\((?:name = \"(\w+)\")?(?:[^\]]|\](?!\s))*\]\s*)*"
                r"(?:#\[[^\]]*\]\s*)*pub(?:\([^)]*\))?\s+fn\s+([\w#]+)",
                rust,
            )
        }
        stub_src = read("python/plotato/_plotato.pyi")
        stub = (
            {
                n.name
                for n in ast.walk(ast.parse(stub_src))
                if isinstance(n, (ast.FunctionDef, ast.ClassDef))
            }
            if stub_src
            else set()
        )
        known = set(re.findall(r"\w+", rust))
        inv["_plotato.pyi names match PyO3 source"] = [
            f"python/plotato/_plotato.pyi: {n} is not in crates/plotato-py"
            for n in sorted(stub - known)
            if not n.startswith("__")
        ] + [
            f"python/plotato/_plotato.pyi: missing {n}" for n in sorted(exposed - stub)
        ]

        # Docs and ABI
        doc_res = (
            docs_future.result()
            if docs_future is not None
            else cd.collect_all_violations(root)
        )
        inv["docstring violations are zero"] = [
            f"{cat}: {item}" for cat, items in doc_res.items() for item in items
        ]
        ffi = ch.check_ffi_header(root)
        inv["C99 ABI has no signature drift"] = list(ffi.errors)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    # Checklists
    ci = "\n".join(
        ln
        for ln in read(".github/workflows/ci.yml").splitlines()
        if not ln.lstrip().startswith("#")
    )
    tests_dir = root / "tests/python"
    tests = (
        "\n".join(p.read_text("utf-8") for p in sorted(tests_dir.glob("*.py")))
        if tests_dir.is_dir()
        else ""
    )
    gates = {
        g: bool((c and re.search(c, ci)) or (t and re.search(t, tests)))
        for g, (c, t) in GATES.items()
    }
    plug = read("python/plotato/plugins.py")
    regs = set(re.findall(r"(?m)^def register_(\w+)", plug))
    unregs = set(re.findall(r"(?m)^def unregister_(\w+)", plug))
    guide = read("CONTRIBUTING.md")
    abi = {
        int(n)
        for f in ("README.md", "ARCHITECTURE.md", "website/src/pages/why-plotato.astro")
        for n in re.findall(
            r"(\d+)(?:-function C99| `plotato_\*` exports"
            r"| `pub \[unsafe\] extern)",
            read(f),
        )
    }
    bench = [
        p
        for d in ("benchmarks", "docs", "scripts", "python", "tests")
        if (root / d).is_dir()
        for p in (root / d).rglob("*")
        if p.suffix in (".py", ".md")
    ]
    arch = read("ARCHITECTURE.md")
    crates_dir = root / "crates"
    crates = (
        [p.name for p in crates_dir.iterdir() if (p / "Cargo.toml").is_file()]
        if crates_dir.is_dir()
        else []
    )
    backends_py = read("python/plotato/backends.py")
    julia_dir = root / "julia/src"
    ext = {
        **{
            f"{k} registry exists": k in regs
            for k in ("scale", "projection", "colormap", "control")
        },
        "backend registry exists": "def register_backend" in backends_py,
        "C99 DisplayList export exists": "plotato_add_display_list_json("
        in read("include/plotato.h"),
        "Rust recipe guide in CONTRIBUTING": "impl PlotRecipe for" in guide,
        "ARCHITECTURE names every crate": bool(crates)
        and all(re.search(rf"\b{c}\b(?!-)", arch) for c in crates),
        "every register_* has unregister_*": bool(regs) and regs <= unregs,
        "py_evaluator is consumed": ".py_evaluator" in plug
        or (
            pkg.is_dir()
            and any(
                "py_evaluator" in p.read_text("utf-8")
                for p in pkg.rglob("*.py")
                if p.name != "plugins.py"
            )
        ),
        "Python recipe API exists": "def register_recipe" in plug,
        "entry point discovery exists": "entry_points(" in plug,
        "external Rust recipe test exists": bool(
            read("crates/plotato/tests/external_recipe_plugin.rs")
        ),
        "Python plugin test exists": "def test_custom_recipe_renders" in tests,
        "Python recipe guide in CONTRIBUTING": "register_recipe" in guide,
        "entry point guide in CONTRIBUTING": "plotato.plugins" in guide,
        "Julia wraps DisplayList": julia_dir.is_dir()
        and any(
            "add_display_list_json" in p.read_text("utf-8")
            for p in julia_dir.glob("*.jl")
        ),
        "R wraps DisplayList": "add_display_list_json" in read("r/src/plotato_r.c"),
        "documented C99 export count is correct": abi == {ffi.rust_count},
        "no home paths in tracked docs or scripts": not any(
            re.search(r"/home/[a-z]\w*/", p.read_text("utf-8", errors="replace"))
            for p in bench
        ),
    }
    met["ci_gates"] = round(sum(gates.values()) / len(gates), 4)
    met["extensibility_checks"] = round(sum(ext.values()) / len(ext), 4)
    return met, inv, {"ci_gates": gates, "extensibility_checks": ext}, per


def score(met: dict[str, float], ref: dict[str, float]) -> dict[str, float]:
    """Compute dimension scores on a 0..10 scale anchored to ``ref``."""

    def one(k: str) -> float:
        if k in CHECKLISTS:
            return 10.0 * met[k]
        return 10.0 * max(0.0, 1.0 - met[k] / (2.0 * ref[k]))

    return {d: round(sum(map(one, ks)) / len(ks), 2) for d, ks in DIMS.items()}


def load_baseline(root: Path, base_ref: str | None) -> dict[str, Any]:
    """Prefer the base commit's copy, so a PR cannot hide a drop by editing it."""
    if base_ref:
        if text := git(root, "show", f"{base_ref}:{BASELINE}"):
            return json.loads(text)
        print(f"No {BASELINE} at {base_ref}; using the working tree copy.")
    return json.loads((root / BASELINE).read_text("utf-8"))


def culprit(
    root: Path, base_ref: str | None, key: str, per: dict[str, dict[str, int]]
) -> str | None:
    """Return the changed file whose count for ``key`` grew most since ``base_ref``."""
    if not base_ref or key not in per:
        return None
    grew: dict[str, int] = {}
    for rel in (git(root, "diff", "--name-only", base_ref) or "").splitlines():
        if rel not in per[key]:
            continue
        old = git(root, "show", f"{base_ref}:{rel}") or ""
        if key == "py_any":
            try:
                was = any_count(list(ast.walk(ast.parse(old)))) if old else 0
            except SyntaxError:
                was = 0
        else:
            import check_file_sizes as cf

            was = unwrap_count(cf.strip_rust_cfg_test_lines(blank(old)))
        grew[rel] = per[key][rel] - was
    return max(grew, key=lambda k: grew[k]) if grew and max(grew.values()) > 0 else None


def esc(s: str) -> str:
    """Escape a GitHub Actions workflow command value."""
    return s.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def main(argv: list[str] | None = None) -> int:
    """Run the engineering scorecard CLI."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--root", type=Path, default=SCRIPTS.parent)
    ap.add_argument("--base-ref", help="commit whose baseline to compare against")
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--json", action="store_true", help="print metrics only")
    a = ap.parse_args(argv)
    t0, root = time.monotonic(), a.root.resolve()
    met, inv, lists, per = measure(root, None if a.update_baseline else a.base_ref)
    if a.json:
        print(json.dumps(met, indent=2, sort_keys=True))
        return 0
    base = load_baseline(root, None if a.update_baseline else a.base_ref)
    now = score(met, base["reference_v080"])
    broken = {k: v for k, v in inv.items() if v}
    if a.update_baseline:
        if broken:
            print("Refusing to update: hard invariants fail:", *broken, sep="\n  ")
            return 1
        base.update(metrics=met, scores=now)
        (root / BASELINE).write_text(
            json.dumps(base, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return 0

    old, old_s = base["metrics"], score(base["metrics"], base["reference_v080"])
    warns: list[tuple[str, str, str]] = []
    for d in DIMS:
        if round(old_s[d] - now[d], 2) >= DIM_DROP:
            warns.append((BASELINE, f"{d} fell", f"{old_s[d]:.2f} -> {now[d]:.2f}"))
    rows = []
    for k in [k for ks in DIMS.values() for k in ks] + list(INFO):
        delta = met[k] - old[k]
        worse = (-delta if k in CHECKLISTS else delta) > TOLERANCE.get(k, 0)
        if worse:
            where = culprit(root, a.base_ref, k, per) or BASELINE
            warns.append((where, f"{k} regressed", f"{old[k]:g} -> {met[k]:g}"))
        rows.append(
            f"| {k} | {old[k]:g} | {met[k]:g} | "
            f"{'worse' if worse else 'same' if delta == 0 else 'ok'} |"
        )
    for name, items in broken.items():
        hit = re.search(r"[\w.-]+(?:/[\w.-]+)+\.\w+", items[0])
        path = hit.group(0) if hit else BASELINE
        print(f"::error file={path},title={esc(name)}::{esc('; '.join(items[:5]))}")
    for f, title, msg in warns[:MAX_ANNOTATIONS]:
        print(f"::warning file={f},title=Scorecard - {esc(title)}::{esc(msg)}")
    if len(warns) > MAX_ANNOTATIONS:
        print(
            f"::warning title=Scorecard::{len(warns) - MAX_ANNOTATIONS} more, see summary"
        )
    md = [
        "## Engineering scorecard",
        "",
        "| Dimension | Base | Now |",
        "|---|---:|---:|",
    ]
    md += [f"| {d} | {old_s[d]:.2f} | {now[d]:.2f} |" for d in DIMS]
    md += ["", "| Hard invariant | Result |", "|---|---|"]
    md += [
        f"| {k} | {'FAIL (' + str(len(v)) + ')' if v else 'pass'} |"
        for k, v in inv.items()
    ]
    md += ["", "| Metric | Base | Now | Status |", "|---|---:|---:|---|", *rows, ""]
    for k, d in lists.items():
        missing = [n for n, ok in d.items() if not ok]
        md.append(f"Open items in `{k}`: {', '.join(missing) or 'none'}")
        md.append("")
    md.append(
        "v0.8.0 scores 5.0 on every debt metric by construction; 10 means zero debt."
    )
    text = "\n".join(md) + "\n"
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
            fh.write(text)
    print(
        f"{len(broken)} hard failure(s), {len(warns)} warning(s), {time.monotonic() - t0:.1f}s"
    )
    return 1 if broken else 0


if __name__ == "__main__":
    raise SystemExit(main())
