"""Tests for portable, collision-free embeddable HTML output (`to_embed_html` & `_repr_html_`)."""

from __future__ import annotations

import json
import re

import numpy as np

import plotato as mp


def _extract_payload(html: str) -> dict:
    match = re.search(
        r'<script\s+type="application/json"[^>]*>(.*?)</script>',
        html,
        flags=re.DOTALL,
    )
    assert match is not None, "Missing embedded interaction JSON payload"
    return json.loads(match.group(1))


def _extract_dom_ids(html: str) -> list[str]:
    without_style = re.sub(
        r"<style\b[^>]*>.*?</style>", "", html, flags=re.DOTALL | re.IGNORECASE
    )
    # Keep <script ...> opening tag attributes (such as id="...-data") while stripping script bodies
    without_script_body = re.sub(
        r"(<script\b[^>]*>).*?</script>",
        r"\1",
        without_style,
        flags=re.DOTALL | re.IGNORECASE,
    )
    ids: list[str] = []
    for tag in re.findall(r"<[^>]+>", without_script_body):
        ids.extend(re.findall(r'\bid="([^"]+)"', tag))
    return ids


def _assert_css_strictly_scoped(html: str, scope_prefix: str) -> None:
    match = re.search(
        r"<style\b[^>]*>(.*?)</style>", html, flags=re.DOTALL | re.IGNORECASE
    )
    assert match is not None, "Missing inline <style> block"
    css = match.group(1)
    rule_count = 0
    for block in css.split("}"):
        if "{" not in block:
            continue
        selector_list, _ = block.split("{", 1)
        for selector in selector_list.split(","):
            sel = selector.strip()
            if not sel:
                continue
            rule_count += 1
            assert sel.startswith(scope_prefix), (
                f"CSS selector {sel!r} leaked outside {scope_prefix!r}"
            )
    assert rule_count >= 10


def _build_rich_figure(*, theme: str | None = None) -> mp.Figure:
    kwargs = {"theme": theme} if theme is not None else {}
    fig, axs = mp.subplots(
        1, 2, suptitle="Embed </script><script>alert(1)</script> Figure", **kwargs
    )
    x = np.linspace(0.0, 2.0 * np.pi, 32)
    axs[0].plot(x, np.sin(x), label="Sine </script>")
    axs[0].bar([0.5, 1.5, 2.5], [0.4, 0.8, 0.6], hatch="/", label="Bars")
    axs[0].legend(loc="ul")
    axs[0].format(title="Signals", xlabel="x", ylabel="y")

    grid = np.arange(16, dtype=np.float64).reshape(4, 4)
    mappable = axs[1].heatmap(grid, cmap="Viridis")
    axs[1].colorbar(mappable, loc="r", label="Intensity")
    axs[1].format(title="Heatmap")
    return fig


def test_to_embed_html_fragment_contract_and_repr_html() -> None:
    fig = _build_rich_figure()

    embed = fig.to_embed_html()
    with mp.rc.context(inlineformat="html"):
        repr_html = fig._repr_html_()
    full_html = fig.to_html()

    # to_html() remains a full standalone HTML5 document
    assert full_html.startswith("<!doctype html>")
    assert full_html.rstrip().endswith("</html>")

    for frag in (embed, repr_html):
        stripped = frag.strip()
        lower = frag.lower()
        assert stripped.startswith('<div class="plotato-embed" id="plotato-embed-')
        assert stripped.endswith("</div>")
        assert "<!doctype" not in lower
        assert "<html" not in lower
        assert "<body" not in lower
        assert "<script src=" not in lower
        assert "<link " not in lower

        without_svg_ns = lower.replace('xmlns="http://www.w3.org/2000/svg"', "")
        assert "http://" not in without_svg_ns
        assert "https://" not in without_svg_ns

        # XSS safety: exactly two structural </script> tags
        assert lower.count("</script>") == 2
        assert "<script>alert(1)</script>" not in frag
        assert "\\u003c/script\\u003e" in frag

        payload = _extract_payload(frag)
        uid = payload["container_id"]
        assert f'id="plotato-embed-{uid}"' in frag
        assert f'data-plotato-uid="{uid}"' in frag
        # Default light figures use the adaptive host theme (transparent, light/dark aware).
        assert 'data-plotato-theme="auto"' in frag
        assert 'data-adaptive="1"' in frag
        _assert_css_strictly_scoped(frag, f"#plotato-embed-{uid}")

        # Interactive controls (pan/box-zoom/reset/hover-snap/SVG+PNG downloads)
        assert 'data-mp-action="box-zoom"' in frag
        assert 'data-mp-action="crosshair"' in frag
        assert 'data-mp-action="reset"' in frag
        assert 'data-mp-action="download-svg"' in frag
        assert 'data-mp-action="download-png"' in frag
        assert 'data-mp-snap-dot="1"' in frag
        assert 'data-mp-zoom-box="1"' in frag
        assert "toBlob" in frag
        assert "image/png" in frag


def test_two_embedded_figures_have_zero_id_collisions_and_theme_adaptation() -> None:
    fig_light = _build_rich_figure()
    fig_dark = _build_rich_figure(theme="dark")

    embed1 = fig_light.to_embed_html()
    embed2 = fig_dark.to_embed_html()

    assert 'data-plotato-theme="auto"' in embed1
    assert 'data-plotato-theme="dark"' in embed2
    assert 'data-adaptive="1"' not in embed2
    # Explicit opaque opt-in keeps the classic fixed light theme.
    assert 'data-plotato-theme="light"' in fig_light.to_embed_html(facecolor="white")

    for frag in (embed1, embed2):
        assert 'id="clip-ax-' not in frag
        assert "url(#clip-ax-" not in frag
        assert 'id="cb-grad-' not in frag
        assert "url(#cb-grad-" not in frag
        assert 'id="hatch-' not in frag
        assert "url(#hatch-" not in frag

    combined = f"{embed1}\n{embed2}"
    ids = _extract_dom_ids(combined)
    assert len(ids) >= 10
    assert len(ids) == len(set(ids)), f"Duplicate IDs found: {ids}"
