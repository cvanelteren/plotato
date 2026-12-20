#!/usr/bin/env python3
"""Fetch unified Plotato download counts across PyPI, crates.io, Julia (GitHub Release artifacts), and Zenodo.

Uses only the Python standard library so it runs in bare GitHub Actions runners
and locally without extra dependencies.

Usage:
    python3 website/scripts/fetch_downloads.py --print
    python3 website/scripts/fetch_downloads.py --out-dir _badges --print
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

USER_AGENT = "plotato-downloads-tracker (https://github.com/cvanelteren/plotato)"
ZENODO_CONCEPT_ID = "25457745"
ZENODO_RECORD_ID = "25457746"


def _get_json(url: str, *, extra_headers: dict[str, str] | None = None, timeout: float = 15.0) -> Any:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _format_count(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 10_000:
        return f"{n / 1_000:.0f}k"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def fetch_pypi(package: str = "plotato") -> tuple[int | None, str]:
    try:
        data = _get_json(f"https://pypistats.org/api/packages/{package}/overall?mirrors=false")
        rows = data.get("data") or []
        total = sum(
            int(r.get("downloads", 0))
            for r in rows
            if isinstance(r, dict) and r.get("category") in ("without_mirrors", None)
        )
        return total, "pypistats (180d, excl. mirrors)"
    except Exception as exc:
        return None, f"unavailable ({type(exc).__name__})"


def fetch_crates(crate: str = "plotato") -> tuple[int | None, str]:
    try:
        data = _get_json(f"https://crates.io/api/v1/crates/{crate}")
        total = int((data.get("crate") or {}).get("downloads", 0))
        return total, "crates.io (all-time)"
    except Exception as exc:
        return None, f"unavailable ({type(exc).__name__})"


def fetch_julia_artifacts(repo: str = "cvanelteren/plotato") -> tuple[int | None, str]:
    headers: dict[str, str] = {}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        releases = _get_json(
            f"https://api.github.com/repos/{repo}/releases?per_page=100",
            extra_headers=headers,
        )
        total = 0
        for rel in releases if isinstance(releases, list) else []:
            for asset in rel.get("assets") or []:
                name = str(asset.get("name", ""))
                if name.startswith("plotato_ffi-") and name.endswith(".tar.gz"):
                    total += int(asset.get("download_count", 0))
        return total, "GitHub Release libplotato_ffi tarballs"
    except Exception as exc:
        return None, f"unavailable ({type(exc).__name__})"


def fetch_zenodo() -> tuple[int | None, str]:
    for url in (
        f"https://zenodo.org/api/records/{ZENODO_CONCEPT_ID}",
        f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}",
    ):
        try:
            data = _get_json(url)
            stats = data.get("stats") or {}
            if "downloads" in stats:
                return int(stats["downloads"]), "Zenodo archive (all versions)"
        except Exception:
            continue
    return None, "unavailable"


def load_previous(path: Path | None) -> dict[str, int]:
    if path is None or not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        split = raw.get("split") or {}
        return {k: int(v) for k, v in split.items() if isinstance(v, (int, float))}
    except Exception:
        return {}


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch unified Plotato download statistics.")
    parser.add_argument("--out-dir", type=Path, help="Directory to write downloads.json and badge JSONs.")
    parser.add_argument("--previous", type=Path, help="Optional previous downloads.json for fallback values.")
    parser.add_argument("--print", dest="do_print", action="store_true", help="Print a summary table.")
    args = parser.parse_args()

    prev = load_previous(args.previous)

    sources = {
        "pypi": fetch_pypi(),
        "crates": fetch_crates(),
        "julia": fetch_julia_artifacts(),
        "zenodo": fetch_zenodo(),
    }

    split: dict[str, int] = {}
    notes: dict[str, str] = {}
    for key, (val, note) in sources.items():
        if val is not None:
            split[key] = max(val, prev.get(key, 0)) if key != "pypi" else val
            notes[key] = note
        else:
            split[key] = prev.get(key, 0)
            notes[key] = f"cached fallback ({note})"

    total = sum(split.values())
    payload = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "total": total,
        "total_formatted": _format_count(total),
        "split": split,
        "sources": notes,
    }

    if args.do_print or args.out_dir is None:
        print(f"Plotato Unified Downloads ({payload['updated_utc'][:10]}): {total:,} total")
        print("-" * 64)
        for key in ("pypi", "crates", "julia", "zenodo"):
            print(f"  {key:<8s} {split[key]:>10,d}   ({notes[key]})")

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "downloads.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        badges = {
            "badge-total.json": ("downloads", _format_count(total), "ebb04d"),
            "badge-pypi.json": ("PyPI downloads", _format_count(split["pypi"]), "ebb04d"),
            "badge-crates.json": ("crates.io downloads", _format_count(split["crates"]), "d95840"),
            "badge-julia.json": ("Julia downloads", _format_count(split["julia"]), "9558B2"),
            "badge-zenodo.json": ("Zenodo downloads", _format_count(split["zenodo"]), "28b7b4"),
        }
        for fname, (label, message, color) in badges.items():
            (args.out_dir / fname).write_text(
                json.dumps(
                    {
                        "schemaVersion": 1,
                        "label": label,
                        "message": message,
                        "color": color,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
