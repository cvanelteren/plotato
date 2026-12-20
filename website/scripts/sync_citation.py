#!/usr/bin/env python3
"""Keep the README.md BibTeX citation block synchronized with CITATION.cff.

Uses only the Python standard library so it runs in minimal CI environments.

Usage:
    python3 website/scripts/sync_citation.py --write   # rewrite README.md block
    python3 website/scripts/sync_citation.py --check   # fail if out of sync
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CFF_PATH = REPO_ROOT / "CITATION.cff"
README_PATH = REPO_ROOT / "README.md"

START_MARKER = "<!-- CITATION_BIBTEX_START -->"
END_MARKER = "<!-- CITATION_BIBTEX_END -->"


def _strip_quotes(val: str) -> str:
    val = val.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        return val[1:-1]
    return val


def parse_cff(text: str) -> dict[str, object]:
    """Parse the top-level fields and authors list from CITATION.cff."""
    scalars: dict[str, str] = {}
    authors: list[dict[str, str]] = []
    in_authors = False
    current_author: dict[str, str] | None = None

    for raw_line in text.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        line = raw_line.strip()

        if indent == 0:
            if current_author is not None:
                authors.append(current_author)
                current_author = None
            in_authors = False
            if line == "authors:":
                in_authors = True
                continue
            if ":" in line:
                key, val = line.split(":", 1)
                val_s = _strip_quotes(val)
                if val_s and val_s not in (">-", ">", "|", "|-"):
                    scalars[key.strip()] = val_s
        elif in_authors:
            if line.startswith("- "):
                if current_author is not None:
                    authors.append(current_author)
                current_author = {}
                rest = line[2:].strip()
                if ":" in rest:
                    k, v = rest.split(":", 1)
                    current_author[k.strip()] = _strip_quotes(v)
            elif current_author is not None and ":" in line:
                k, v = line.split(":", 1)
                current_author[k.strip()] = _strip_quotes(v)

    if current_author is not None:
        authors.append(current_author)

    return {"scalars": scalars, "authors": authors}


def render_bibtex(cff: dict[str, object]) -> str:
    scalars = cff["scalars"]
    authors = cff["authors"]
    assert isinstance(scalars, dict)
    assert isinstance(authors, list)

    formatted_authors: list[str] = []
    for author in authors:
        family = author.get("family-names", "").strip()
        given = author.get("given-names", "").strip()
        if family and given:
            formatted_authors.append(f"{family}, {given}")
        elif family or given:
            formatted_authors.append(family or given)

    author_str = " and ".join(formatted_authors) if formatted_authors else "van Elteren, Casper"
    first_family = (
        re.sub(r"[^a-z0-9]+", "_", authors[0].get("family-names", "plotato").lower()).strip("_")
        if authors
        else "plotato"
    )
    title = scalars.get("title", "Plotato")
    version = scalars.get("version", "").lstrip("v")
    date_released = scalars.get("date-released", "2026-12-20")
    year = date_released[:4] if len(date_released) >= 4 else "2026"
    doi = scalars.get("doi", "")
    url = f"https://doi.org/{doi}" if doi else scalars.get("repository-code", "https://github.com/cvanelteren/plotato")

    lines = [
        "```bibtex",
        f"@software{{{first_family}_plotato,",
        f"  author  = {{{author_str}}},",
        f"  title   = {{{title}}},",
        f"  year    = {{{year}}},",
        f"  version = {{{version}}},",
    ]
    if doi:
        lines.append(f"  doi     = {{{doi}}},")
    lines.append(f"  url     = {{{url}}}")
    lines.append("}")
    lines.append("```")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync README.md BibTeX with CITATION.cff.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="Rewrite the BibTeX block in README.md.")
    mode.add_argument("--check", action="store_true", help="Exit non-zero if README.md is out of sync.")
    args = parser.parse_args()

    cff = parse_cff(CFF_PATH.read_text(encoding="utf-8"))
    expected_block = f"{START_MARKER}\n{render_bibtex(cff)}\n{END_MARKER}"

    readme_text = README_PATH.read_text(encoding="utf-8")
    pattern = re.compile(
        re.escape(START_MARKER) + r".*?" + re.escape(END_MARKER),
        re.DOTALL,
    )
    match = pattern.search(readme_text)
    if match is None:
        print(
            f"ERROR: Missing {START_MARKER} ... {END_MARKER} markers in {README_PATH.name}.",
            file=sys.stderr,
        )
        return 1

    if args.check:
        if match.group(0) != expected_block:
            print(
                "ERROR: README.md BibTeX citation block is out of sync with CITATION.cff.\n"
                "Run: python3 website/scripts/sync_citation.py --write",
                file=sys.stderr,
            )
            return 1
        print("Citation sync check PASSED: README.md BibTeX matches CITATION.cff.")
        return 0

    updated = pattern.sub(lambda _m: expected_block, readme_text, count=1)
    if updated != readme_text:
        README_PATH.write_text(updated, encoding="utf-8")
        print("Updated README.md BibTeX block from CITATION.cff.")
    else:
        print("README.md BibTeX block is already up to date.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
