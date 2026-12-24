#!/usr/bin/env python3
"""Dead-link and asset checker for the Plotato static website and repo docs.

Pure-stdlib Python 3 script that verifies:
  1. Built Astro static site (`website/dist/`):
     - Every internal `href` resolves to an existing file or `<dir>/index.html`.
     - Every `#fragment` on an internal link resolves to an actual `id` (or
       `<a name>`) on the target HTML page.
     - Every local asset `src` / `srcset` (`<img>`, `<script>`, `<source>`,
       `<video>`, `<audio>`, `<iframe>`, `<embed>`) and local `<link href>`
       (stylesheets, icons, manifests, preloads) resolves to an existing file.
  2. Repo root Markdown (`README.md`, `AI_POLICY.md`):
     - Every relative local file or image link in Markdown syntax (`[...](...)`,
       `![...](...)`) and embedded HTML (`<a href="...">`, `<img src="...">`,
       `<source src="...">`) exists on disk.

External URLs (`http://`, `https://`, `mailto:`, `javascript:`, `data:`, etc.)
are skipped by default so CI is fast and deterministic. Pass `--check-external`
for a manual check of external `http(s)://` links.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable

SKIP_SCHEMES = (
    "http://",
    "https://",
    "mailto:",
    "tel:",
    "javascript:",
    "data:",
    "blob:",
    "about:",
    "//",
)

# `<link rel="...">` values that point to local assets we should verify.
CHECKED_LINK_RELS = {
    "stylesheet",
    "icon",
    "shortcut",
    "apple-touch-icon",
    "mask-icon",
    "manifest",
    "preload",
    "modulepreload",
    "prefetch",
}

SRC_TAGS = {"img", "script", "source", "video", "audio", "iframe", "embed", "track"}

FENCED_CODE_RE = re.compile(
    r"(^|\n)([ \t]*)(`{3,}|~{3,})[^\n]*\n.*?\n\2\3[ \t]*(?=\n|$)", re.DOTALL
)
INLINE_CODE_RE = re.compile(r"(`+)([^`]*?)\1")
# Matches `[text](target)` and `![alt](target)` (with optional title and <angle> target).
MD_LINK_RE = re.compile(
    r"!?\[[^\]]*\]\(\s*(<[^>]+>|[^)\s]+)(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^)]*\)))?\s*\)"
)
# Matches reference-style Markdown link definitions: `[id]: target`
MD_REF_DEF_RE = re.compile(r"(?m)^[ \t]{0,3}\[[^\]]+\]:[ \t]*(<[^>]+>|[^\s]+)")
# Matches literal Sphinx/reST inline roles that should never leak into built HTML prose
RAW_SPHINX_ROLE_RE = re.compile(
    r":(?:py:)?(?:class|func|meth|attr|mod|obj|exc|data|const|ref|doc|any):`[^`]+`"
)
_SKIP_PROSE_TAGS = {"script", "style", "pre"}


@dataclass(frozen=True)
class BrokenLink:
    source: str
    target: str
    reason: str


@dataclass
class ParsedHTML:
    ids: set[str]
    hrefs: list[tuple[str, str]]  # (tag_desc, raw_href)
    assets: list[tuple[str, str]]  # (tag_desc, raw_src_or_href)
    external: set[str]
    raw_rst_roles: list[str]


class PageParser(HTMLParser):
    """Fast single-pass HTML parser collecting IDs, links, and local assets."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: set[str] = set()
        self.hrefs: list[tuple[str, str]] = []
        self.assets: list[tuple[str, str]] = []
        self.external: set[str] = set()
        self.raw_rst_roles: list[str] = []
        self._skip_prose_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIP_PROSE_TAGS:
            self._skip_prose_depth += 1
        attr_map = {k.lower(): (v if v is not None else "") for k, v in attrs}

        el_id = attr_map.get("id", "").strip()
        if el_id:
            self.ids.add(el_id)

        if tag == "a":
            name = attr_map.get("name", "").strip()
            if name:
                self.ids.add(name)
            href = attr_map.get("href")
            if href is not None and href.strip():
                self._record_href("<a href>", href.strip())
        elif tag == "area":
            href = attr_map.get("href")
            if href is not None and href.strip():
                self._record_href("<area href>", href.strip())
        elif tag == "link":
            href = attr_map.get("href", "").strip()
            rel_tokens = {r.lower() for r in attr_map.get("rel", "").split()}
            if href and (rel_tokens & CHECKED_LINK_RELS):
                self._record_asset(f'<link rel="{attr_map.get("rel", "")}">', href)
        elif tag in SRC_TAGS:
            src = attr_map.get("src", "").strip()
            if src:
                self._record_asset(f"<{tag} src>", src)
            srcset = attr_map.get("srcset", "").strip()
            if srcset:
                for candidate in _parse_srcset(srcset):
                    self._record_asset(f"<{tag} srcset>", candidate)
            if tag == "video":
                poster = attr_map.get("poster", "").strip()
                if poster:
                    self._record_asset("<video poster>", poster)
        elif tag == "input" and attr_map.get("type", "").lower() == "image":
            src = attr_map.get("src", "").strip()
            if src:
                self._record_asset("<input src>", src)
        elif tag == "object":
            data = attr_map.get("data", "").strip()
            if data:
                self._record_asset("<object data>", data)

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_PROSE_TAGS and self._skip_prose_depth > 0:
            self._skip_prose_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_prose_depth > 0 or "`" not in data:
            return
        for match in RAW_SPHINX_ROLE_RE.finditer(data):
            self.raw_rst_roles.append(match.group(0))

    def _record_href(self, desc: str, url: str) -> None:
        if _is_external_http(url):
            self.external.add(url)
            return
        if _should_skip(url):
            return
        self.hrefs.append((desc, url))

    def _record_asset(self, desc: str, url: str) -> None:
        if _is_external_http(url):
            self.external.add(url)
            return
        if _should_skip(url):
            return
        self.assets.append((desc, url))


class MarkdownHTMLParser(HTMLParser):
    """Extract local href/src attributes from HTML tags embedded in Markdown."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[tuple[str, str]] = []
        self.external: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v if v is not None else "") for k, v in attrs}
        if tag in ("a", "area"):
            href = attr_map.get("href", "").strip()
            if href:
                self._record(f"<{tag} href>", href)
        elif tag in SRC_TAGS:
            src = attr_map.get("src", "").strip()
            if src:
                self._record(f"<{tag} src>", src)
            srcset = attr_map.get("srcset", "").strip()
            if srcset:
                for candidate in _parse_srcset(srcset):
                    self._record(f"<{tag} srcset>", candidate)

    def _record(self, desc: str, url: str) -> None:
        if _is_external_http(url):
            self.external.add(url)
            return
        if _should_skip(url):
            return
        self.links.append((desc, url))


def _parse_srcset(srcset: str) -> list[str]:
    """Parse HTML `srcset` attribute into individual URLs."""
    urls: list[str] = []
    for part in srcset.split(","):
        token = part.strip().split()
        if token:
            urls.append(token[0])
    return urls


def _is_external_http(url: str) -> bool:
    lower = url.lower()
    return lower.startswith("http://") or lower.startswith("https://")


def _should_skip(url: str) -> bool:
    lower = url.lower()
    return any(lower.startswith(prefix) for prefix in SKIP_SCHEMES)


def _strip_base(url_path: str, base_prefix: str) -> str | None:
    """Strip configured Astro base path prefix (if non-root). Returns None if outside base."""
    if not base_prefix:
        return url_path
    if url_path == base_prefix:
        return "/"
    if url_path.startswith(base_prefix + "/"):
        return url_path[len(base_prefix) :]
    return None


def _resolve_dist_path(
    dist_dir: Path,
    source_html: Path,
    raw_path: str,
    base_prefix: str,
    allow_dir_index: bool,
) -> tuple[Path | None, str | None]:
    """Resolve an internal URL path to a file inside `dist_dir`.

    Returns `(resolved_path, error_reason)`.
    """
    decoded = urllib.parse.unquote(raw_path)
    if decoded == "":
        return source_html, None

    if decoded.startswith("/"):
        stripped = _strip_base(decoded, base_prefix)
        if stripped is None:
            return None, f"path does not match configured base '{base_prefix}'"
        rel = stripped.lstrip("/")
        candidate = (dist_dir / rel).resolve()
    else:
        candidate = (source_html.parent / decoded).resolve()

    # Prevent escaping outside dist_dir.
    try:
        candidate.relative_to(dist_dir)
    except ValueError:
        return None, "path escapes website/dist directory"

    if candidate.is_file():
        return candidate, None

    if allow_dir_index:
        if candidate.is_dir():
            index_file = candidate / "index.html"
            if index_file.is_file():
                return index_file, None
            return None, "directory has no index.html"
        # Clean URL without extension (e.g. `/api/foo` -> `dist/api/foo.html` or `dist/api/foo/index.html`)
        html_sibling = (
            candidate.with_suffix(candidate.suffix + ".html")
            if candidate.suffix
            else candidate.with_suffix(".html")
        )
        if html_sibling.is_file():
            return html_sibling, None

    return None, "target file does not exist in dist/"


def check_dist(
    dist_dir: Path,
    base_prefix: str = "",
) -> tuple[list[BrokenLink], dict[str, int], dict[str, set[str]]]:
    """Check all built HTML files inside `dist_dir`."""
    dist_dir = dist_dir.resolve()
    if not dist_dir.is_dir():
        return (
            [
                BrokenLink(
                    str(dist_dir),
                    str(dist_dir),
                    "dist directory does not exist (run `pnpm build` first)",
                )
            ],
            {"pages": 0, "links": 0, "assets": 0},
            {},
        )

    html_files = sorted(dist_dir.rglob("*.html"))
    if not html_files:
        return (
            [BrokenLink(str(dist_dir), str(dist_dir), "no .html files found in dist/")],
            {"pages": 0, "links": 0, "assets": 0},
            {},
        )

    # Pass 1: parse all HTML pages once (collect IDs, links, and assets).
    parsed_pages: dict[Path, ParsedHTML] = {}
    external_refs: dict[str, set[str]] = {}

    for html_path in html_files:
        parser = PageParser()
        parser.feed(html_path.read_text(encoding="utf-8", errors="replace"))
        parser.close()
        parsed_pages[html_path] = ParsedHTML(
            ids=parser.ids,
            hrefs=parser.hrefs,
            assets=parser.assets,
            external=parser.external,
            raw_rst_roles=parser.raw_rst_roles,
        )
        rel_src = f"website/dist/{html_path.relative_to(dist_dir).as_posix()}"
        for ext_url in parser.external:
            external_refs.setdefault(ext_url, set()).add(rel_src)

    # Pass 2: verify every internal href, fragment, and local asset.
    broken: list[BrokenLink] = []
    links_checked = 0
    assets_checked = 0

    for html_path, parsed in parsed_pages.items():
        rel_src = f"website/dist/{html_path.relative_to(dist_dir).as_posix()}"

        for raw_role in parsed.raw_rst_roles:
            broken.append(
                BrokenLink(
                    rel_src,
                    raw_role,
                    "raw Sphinx/reST role leaked into built HTML prose",
                )
            )

        for desc, raw_href in parsed.hrefs:
            links_checked += 1
            split = urllib.parse.urlsplit(raw_href)
            path_part = split.path
            fragment = urllib.parse.unquote(split.fragment)

            if path_part == "":
                # Same-page fragment link (`#...`).
                if fragment == "":
                    # Plain `#` top-of-page anchor.
                    continue
                if fragment not in parsed.ids:
                    broken.append(
                        BrokenLink(
                            rel_src,
                            raw_href,
                            f"fragment '#{fragment}' not found on page ({desc})",
                        )
                    )
                continue

            target_file, err = _resolve_dist_path(
                dist_dir=dist_dir,
                source_html=html_path,
                raw_path=path_part,
                base_prefix=base_prefix,
                allow_dir_index=True,
            )
            if err is not None or target_file is None:
                broken.append(BrokenLink(rel_src, raw_href, f"{err} ({desc})"))
                continue

            if fragment:
                target_parsed = parsed_pages.get(target_file)
                if target_parsed is None:
                    # Target is a non-HTML file (e.g., SVG/PDF with a fragment); skip ID check.
                    continue
                if fragment not in target_parsed.ids:
                    target_rel = target_file.relative_to(dist_dir).as_posix()
                    broken.append(
                        BrokenLink(
                            rel_src,
                            raw_href,
                            f"fragment '#{fragment}' not found in {target_rel} ({desc})",
                        )
                    )

        for desc, raw_asset in parsed.assets:
            assets_checked += 1
            split = urllib.parse.urlsplit(raw_asset)
            path_part = split.path
            if not path_part:
                broken.append(
                    BrokenLink(rel_src, raw_asset, f"empty asset path ({desc})")
                )
                continue
            target_file, err = _resolve_dist_path(
                dist_dir=dist_dir,
                source_html=html_path,
                raw_path=path_part,
                base_prefix=base_prefix,
                allow_dir_index=False,
            )
            if err is not None or target_file is None:
                broken.append(BrokenLink(rel_src, raw_asset, f"{err} ({desc})"))

    stats = {
        "pages": len(html_files),
        "links": links_checked,
        "assets": assets_checked,
    }
    return broken, stats, external_refs


def _strip_markdown_code(text: str) -> str:
    """Remove fenced code blocks and inline code spans while preserving structure."""
    without_fences = FENCED_CODE_RE.sub(lambda m: m.group(1), text)
    return INLINE_CODE_RE.sub("", without_fences)


def check_markdown_files(
    repo_root: Path,
    md_files: Iterable[Path],
) -> tuple[list[BrokenLink], dict[str, int], dict[str, set[str]]]:
    """Check relative local links and images in repository Markdown files."""
    repo_root = repo_root.resolve()
    broken: list[BrokenLink] = []
    external_refs: dict[str, set[str]] = {}
    files_checked = 0
    links_checked = 0

    for md_path in md_files:
        md_path = md_path.resolve()
        try:
            rel_src = md_path.relative_to(repo_root).as_posix()
        except ValueError:
            rel_src = str(md_path)

        if not md_path.is_file():
            broken.append(BrokenLink(rel_src, rel_src, "markdown file does not exist"))
            continue

        files_checked += 1
        raw_text = md_path.read_text(encoding="utf-8", errors="replace")
        cleaned = _strip_markdown_code(raw_text)

        targets: list[tuple[str, str]] = []

        # 1. Markdown `[text](target)`, `![alt](target)`, and `[id]: target` links.
        for pattern, desc in (
            (MD_LINK_RE, "markdown link"),
            (MD_REF_DEF_RE, "markdown ref link"),
        ):
            for match in pattern.finditer(cleaned):
                raw_target = match.group(1).strip()
                if raw_target.startswith("<") and raw_target.endswith(">"):
                    raw_target = raw_target[1:-1].strip()
                if not raw_target:
                    continue
                if _is_external_http(raw_target):
                    external_refs.setdefault(raw_target, set()).add(rel_src)
                    continue
                if _should_skip(raw_target):
                    continue
                targets.append((desc, raw_target))

        # 2. Embedded HTML `<a href="...">`, `<img src="...">`, etc.
        html_parser = MarkdownHTMLParser()
        html_parser.feed(cleaned)
        html_parser.close()
        targets.extend(html_parser.links)
        for ext_url in html_parser.external:
            external_refs.setdefault(ext_url, set()).add(rel_src)

        for desc, raw_target in targets:
            split = urllib.parse.urlsplit(raw_target)
            path_part = urllib.parse.unquote(split.path)
            if not path_part:
                # Same-file `#anchor` link in Markdown.
                continue

            links_checked += 1
            if path_part.startswith("/"):
                candidate = (repo_root / path_part.lstrip("/")).resolve()
            else:
                candidate = (md_path.parent / path_part).resolve()

            try:
                candidate.relative_to(repo_root)
            except ValueError:
                broken.append(
                    BrokenLink(
                        rel_src, raw_target, f"path escapes repository root ({desc})"
                    )
                )
                continue

            if not candidate.exists():
                broken.append(
                    BrokenLink(
                        rel_src,
                        raw_target,
                        f"target path does not exist on disk ({desc})",
                    )
                )

    return (
        broken,
        {"markdown_files": files_checked, "markdown_links": links_checked},
        external_refs,
    )


def _probe_external_url(url: str, timeout: float) -> str | None:
    """Return an error reason string if `url` fails, or None if reachable."""
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; PlotatoLinkChecker/1.0; +https://plotato.dev)",
        "Accept": "*/*",
    }
    for method in ("HEAD", "GET"):
        req = urllib.request.Request(url, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if 200 <= status < 400:
                    return None
                if method == "HEAD" and status in (403, 405, 501):
                    continue
                return f"HTTP {status}"
        except urllib.error.HTTPError as exc:
            if method == "HEAD" and exc.code in (403, 405, 501):
                continue
            return f"HTTP {exc.code}"
        except Exception as exc:  # noqa: BLE001
            if method == "HEAD":
                continue
            return f"{type(exc).__name__}: {exc}"
    return "request failed"


def check_external_urls(
    external_refs: dict[str, set[str]],
    timeout: float = 10.0,
    workers: int = 8,
) -> tuple[list[BrokenLink], int]:
    """Concurrently check unique external HTTP(S) URLs."""
    broken: list[BrokenLink] = []
    urls = sorted(external_refs.keys())
    if not urls:
        return broken, 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(_probe_external_url, url, timeout): url for url in urls
        }
        for future in concurrent.futures.as_completed(future_map):
            url = future_map[future]
            err = future.result()
            if err is not None:
                sources = sorted(external_refs[url])
                src_label = (
                    sources[0]
                    if len(sources) == 1
                    else f"{sources[0]} (+{len(sources) - 1} more)"
                )
                broken.append(
                    BrokenLink(src_label, url, f"external link failed: {err}")
                )

    broken.sort(key=lambda b: (b.source, b.target))
    return broken, len(urls)


def check_seo_consistency(
    dist_dir: Path,
    *,
    site_url: str,
    base_prefix: str,
) -> list[BrokenLink]:
    """Verify robots.txt, sitemap.xml, and HTML canonical URLs share one base."""
    broken: list[BrokenLink] = []
    parsed_site = urllib.parse.urlparse(site_url)
    origin = f"{parsed_site.scheme}://{parsed_site.netloc}"
    expected_sitemap = f"{origin}{base_prefix}/sitemap.xml"

    sitemap_path = dist_dir / "sitemap.xml"
    robots_path = dist_dir / "robots.txt"
    sitemap_urls: set[str] = set()
    if sitemap_path.is_file():
        sitemap_xml = sitemap_path.read_text(encoding="utf-8", errors="replace")
        sitemap_urls = set(re.findall(r"<loc>([^<]+)</loc>", sitemap_xml))
        if not sitemap_urls:
            broken.append(
                BrokenLink(
                    "dist/sitemap.xml", "", "sitemap.xml contains no <loc> entries"
                )
            )
    else:
        broken.append(BrokenLink("dist/sitemap.xml", "", "missing dist/sitemap.xml"))

    if robots_path.is_file():
        robots_txt = robots_path.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"(?m)^Sitemap:\s*(\S+)\s*$", robots_txt)
        actual_sm = m.group(1) if m else ""
        if actual_sm != expected_sitemap:
            broken.append(
                BrokenLink(
                    "dist/robots.txt",
                    actual_sm,
                    f"Sitemap directive does not match expected {expected_sitemap!r}",
                )
            )
    else:
        broken.append(BrokenLink("dist/robots.txt", "", "missing dist/robots.txt"))

    if sitemap_urls:
        canonical_re = re.compile(
            r'<link\b[^>]*rel=["\']canonical["\'][^>]*href=["\']([^"\']+)["\']',
            re.IGNORECASE,
        )
        for html_file in sorted(dist_dir.rglob("*.html")):
            rel = html_file.relative_to(dist_dir).as_posix()
            if rel == "404.html" or rel.endswith("/404.html"):
                continue
            text = html_file.read_text(encoding="utf-8", errors="replace")
            cm = canonical_re.search(text)
            if cm:
                canon = cm.group(1)
                if canon not in sitemap_urls:
                    broken.append(
                        BrokenLink(
                            f"dist/{rel}",
                            canon,
                            "canonical URL missing from dist/sitemap.xml",
                        )
                    )
    return broken


def main(argv: list[str] | None = None) -> int:
    script_dir = Path(__file__).resolve().parent
    default_website_dir = script_dir.parent
    default_repo_root = default_website_dir.parent
    default_dist_dir = default_website_dir / "dist"
    default_site = os.environ.get(
        "ASTRO_SITE", "https://plotato.readthedocs.io/en/latest/"
    ).strip()
    default_base = (
        os.environ.get("ASTRO_BASE", "").strip()
        or urllib.parse.urlparse(default_site).path
        or "/"
    )

    parser = argparse.ArgumentParser(
        description="Check internal links, fragments, and local assets in Plotato's built site and repo docs."
    )
    parser.add_argument(
        "--dist",
        type=Path,
        default=default_dist_dir,
        help="Path to built Astro dist directory (default: website/dist)",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=default_repo_root,
        help="Path to repository root (default: parent of website/)",
    )
    parser.add_argument(
        "--markdown",
        nargs="*",
        default=["README.md", "AI_POLICY.md"],
        help="Repo-root-relative Markdown files to check (default: README.md AI_POLICY.md)",
    )
    parser.add_argument(
        "--base",
        default=default_base,
        help="Configured Astro base path (default: ASTRO_BASE env or '/')",
    )
    parser.add_argument(
        "--check-external",
        action="store_true",
        help="Also verify external http(s):// links (disabled by default for CI stability)",
    )
    parser.add_argument(
        "--external-timeout",
        type=float,
        default=10.0,
        help="Timeout in seconds per external URL request (default: 10.0)",
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    base_prefix = args.base.rstrip("/")
    if base_prefix == "/":
        base_prefix = ""

    dist_broken, dist_stats, dist_ext = check_dist(args.dist, base_prefix=base_prefix)
    seo_broken = check_seo_consistency(
        args.dist, site_url=default_site, base_prefix=base_prefix
    )

    md_paths = [args.repo_root / rel for rel in args.markdown]
    md_broken, md_stats, md_ext = check_markdown_files(args.repo_root, md_paths)

    all_broken: list[BrokenLink] = [*dist_broken, *seo_broken, *md_broken]

    ext_checked = 0
    if args.check_external:
        merged_ext: dict[str, set[str]] = {}
        for mapping in (dist_ext, md_ext):
            for url, srcs in mapping.items():
                merged_ext.setdefault(url, set()).update(srcs)
        ext_broken, ext_checked = check_external_urls(
            merged_ext, timeout=args.external_timeout
        )
        all_broken.extend(ext_broken)

    elapsed = time.perf_counter() - t0

    if all_broken:
        print(
            f"Dead link check FAILED: {len(all_broken)} broken link(s) found ({elapsed:.2f}s)\n"
        )
        for item in all_broken:
            print(f"  - ({item.source}, {item.target!r}, {item.reason})")
        print(
            f"\nChecked: {dist_stats['pages']} HTML pages, {dist_stats['links']} internal links, "
            f"{dist_stats['assets']} local assets, {md_stats['markdown_files']} markdown files "
            f"({md_stats['markdown_links']} local links)"
            + (f", {ext_checked} external URLs" if args.check_external else "")
            + f" -> {len(all_broken)} broken."
        )
        return 1

    print(
        f"Dead link check PASSED ({elapsed:.2f}s): "
        f"{dist_stats['pages']} HTML pages checked, "
        f"{dist_stats['links']} internal links checked, "
        f"{dist_stats['assets']} local assets checked, "
        f"{md_stats['markdown_files']} markdown files ({md_stats['markdown_links']} local links) checked"
        + (f", {ext_checked} external URLs checked" if args.check_external else "")
        + ", 0 broken."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
