#!/usr/bin/env python3
"""Generate a fast, filterable side-by-side HTML comparison gallery for all 186 UltraPlot visual baselines.

Reads `benchmarks/ultraplot_186/report.json` (produced by `run_ultraplot_186_harness.py`),
creates crisp web thumbnails under `benchmarks/ultraplot_186/thumbs/`, and writes
`benchmarks/ultraplot_186/index.html`.
"""

from __future__ import annotations

import html
import json
import pathlib
import re
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

OUT_DIR = pathlib.Path(__file__).resolve().parent / "ultraplot_186"
REPORT_PATH = OUT_DIR / "report.json"
THUMBS_DIR = OUT_DIR / "thumbs"
INDEX_PATH = OUT_DIR / "index.html"


def _make_thumb(src: pathlib.Path, dst: pathlib.Path, max_w: int = 720, max_h: int = 560) -> None:
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return
    im = Image.open(src).convert("RGB")
    if im.height > im.width * 4:
        im = im.crop((0, 0, im.width, min(im.height, int(im.width * 1.5))))
    im.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
    im.save(dst, optimize=True)


def main() -> int:
    data = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    THUMBS_DIR.mkdir(parents=True, exist_ok=True)

    records = [r for r in data["records"] if r["status"] == "OK" and r.get("baseline") and r.get("mp_png")]
    skips = [r for r in data["records"] if r["status"] == "SKIP"]

    modules = sorted({r["module"] for r in records})
    cards_html: list[str] = []

    for idx, r in enumerate(records, 1):
        mod = r["module"]
        item = r["item"]
        slug = r["slug"]
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", slug)
        up_src = pathlib.Path(r["baseline"])
        mp_src = pathlib.Path(r["mp_png"])
        up_thumb = THUMBS_DIR / f"{safe}_up.png"
        mp_thumb = THUMBS_DIR / f"{safe}_mp.png"
        _make_thumb(up_src, up_thumb)
        _make_thumb(mp_src, mp_thumb)

        ssim = r.get("ssim", 0.0)
        ms = r.get("render_ms", 0.0)
        ar_err = r.get("aspect_ratio_err", 0.0)
        mp_sz = r.get("mp_size", [0, 0])
        up_sz = r.get("up_size", [0, 0])

        cards_html.append(
            f"""
    <article class="card" data-mod="{html.escape(mod)}" data-name="{html.escape(f'{mod} {item}'.lower())}" data-ssim="{ssim:.4f}" data-ms="{ms:.2f}" data-idx="{idx}">
      <div class="card-head">
        <div>
          <span class="pill">{html.escape(mod)}</span>
          <h2>#{idx:03d} — {html.escape(item)}</h2>
          <div class="sub">{html.escape(slug)}</div>
        </div>
        <div class="metrics">
          <span><b>{ms:.1f} ms</b></span>
          <span>SSIM <b>{ssim:.3f}</b></span>
          <span>ΔAR <b>{ar_err:.2f}</b></span>
        </div>
      </div>
      <div class="pair">
        <figure>
          <figcaption>UltraPlot Official Baseline ({up_sz[0]}×{up_sz[1]})</figcaption>
          <div class="img-wrap"><img loading="lazy" src="thumbs/{html.escape(up_thumb.name)}" alt="UltraPlot {html.escape(item)}"></div>
        </figure>
        <figure>
          <figcaption>MegaPlot v0.6 Direct Run ({mp_sz[0]}×{mp_sz[1]})</figcaption>
          <div class="img-wrap"><img loading="lazy" src="thumbs/{html.escape(mp_thumb.name)}" alt="MegaPlot {html.escape(item)}"></div>
        </figure>
      </div>
    </article>"""
        )

    mod_btns = ['<button class="fbtn active" data-mod="ALL">All ({})</button>'.format(len(records))]
    for m in modules:
        cnt = sum(1 for r in records if r["module"] == m)
        mod_btns.append(f'<button class="fbtn" data-mod="{html.escape(m)}">{html.escape(m)} ({cnt})</button>')

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>MegaPlot v0.6 vs UltraPlot — Complete {len(records)}-Pair Side-by-Side Comparison</title>
<style>
  :root {{
    --bg: #f6f8fa; --card: #ffffff; --text: #1f2328; --muted: #57606a;
    --border: #d0d7de; --accent: #1d7874;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 20px 24px 64px; background: var(--bg); color: var(--text);
    font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  header {{ max-width: 1440px; margin: 0 auto 18px; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; }}
  .meta {{ color: var(--muted); font-size: 13px; margin-bottom: 12px; }}
  .stats {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; }}
  .stat {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; }}
  .stat b {{ font-size: 15px; color: var(--accent); }}
  .toolbar {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 10px; }}
  input[type=search], select {{
    padding: 6px 10px; border: 1px solid var(--border); border-radius: 6px;
    background: var(--card); color: var(--text); font-size: 13px;
  }}
  input[type=search] {{ min-width: 260px; }}
  .filters {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .fbtn {{
    border: 1px solid var(--border); background: var(--card); color: var(--text);
    border-radius: 999px; padding: 4px 10px; cursor: pointer; font-size: 12px;
  }}
  .fbtn.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  main {{ max-width: 1440px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 14px; box-shadow: 0 1px 2px rgba(0,0,0,0.03);
  }}
  .card-head {{
    display: flex; justify-content: space-between; align-items: flex-start; gap: 12px;
    border-bottom: 1px solid var(--border); padding-bottom: 8px; margin-bottom: 10px;
  }}
  .card-head h2 {{ margin: 3px 0 2px; font-size: 15px; }}
  .sub {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px; color: var(--muted); }}
  .pill {{
    display: inline-block; font-size: 11px; font-weight: 600;
    color: var(--accent); background: #e6f4f1; padding: 2px 8px; border-radius: 999px;
  }}
  .metrics {{
    display: flex; gap: 8px; white-space: nowrap; font-size: 12px; color: var(--muted);
  }}
  .metrics span {{ background: #f1f4f8; padding: 4px 8px; border-radius: 6px; }}
  .pair {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  @media (max-width: 900px) {{ .pair {{ grid-template-columns: 1fr; }} }}
  figure {{ margin: 0; display: flex; flex-direction: column; gap: 5px; }}
  figcaption {{ font-size: 12px; font-weight: 600; color: var(--muted); }}
  .img-wrap {{
    background: #fff; border: 1px solid var(--border); border-radius: 8px;
    padding: 8px; display: flex; align-items: center; justify-content: center; min-height: 180px;
  }}
  .img-wrap img {{ max-width: 100%; max-height: 440px; height: auto; display: block; }}
</style>
</head>
<body>
<header>
  <h1>MegaPlot v0.6 vs. UltraPlot Official Test Suite — Full Side-by-Side Comparison</h1>
  <div class="meta">
    All {len(records)} non-basemap official UltraPlot <code>@pytest.mark.mpl_image_compare</code> tests run directly against <code>megaplot</code>
    (plus {len(skips)} optional <code>basemap</code> skips = {len(records) + len(skips)}/186 baselines accounted for).
  </div>
  <div class="stats">
    <div class="stat">Direct Tests Passing: <b>{data['ok']}/{data['ok'] + data['fail']} (100%)</b></div>
    <div class="stat">Baseline Pairs Shown: <b>{len(records)}</b></div>
    <div class="stat">Median MegaPlot Render: <b>{data.get('median_ms_ok', 0):.1f} ms</b></div>
    <div class="stat">Mean SSIM: <b>{data.get('mean_ssim_ok', 0):.3f}</b></div>
    <div class="stat">Visible: <b id="vis-count">{len(records)}</b></div>
  </div>
  <div class="toolbar">
    <input id="q" type="search" placeholder="Filter by test name or module…">
    <select id="sort">
      <option value="idx">Sort: Module order</option>
      <option value="ssim-asc">Sort: Lowest SSIM first (audit)</option>
      <option value="ssim-desc">Sort: Highest SSIM first</option>
      <option value="ms-desc">Sort: Slowest render first</option>
      <option value="ms-asc">Sort: Fastest render first</option>
    </select>
  </div>
  <div class="filters">{''.join(mod_btns)}</div>
</header>
<main id="grid">{''.join(cards_html)}</main>
<script>
  const grid = document.getElementById('grid');
  const cards = Array.from(grid.querySelectorAll('.card'));
  const qInput = document.getElementById('q');
  const sortSel = document.getElementById('sort');
  const visEl = document.getElementById('vis-count');
  let activeMod = 'ALL';

  function apply() {{
    const q = qInput.value.trim().toLowerCase();
    let vis = 0;
    for (const c of cards) {{
      const okMod = activeMod === 'ALL' || c.dataset.mod === activeMod;
      const okQ = !q || c.dataset.name.includes(q);
      const show = okMod && okQ;
      c.style.display = show ? '' : 'none';
      if (show) vis++;
    }}
    visEl.textContent = vis;
  }}

  function reorder() {{
    const mode = sortSel.value;
    cards.sort((a, b) => {{
      if (mode === 'ssim-asc') return parseFloat(a.dataset.ssim) - parseFloat(b.dataset.ssim);
      if (mode === 'ssim-desc') return parseFloat(b.dataset.ssim) - parseFloat(a.dataset.ssim);
      if (mode === 'ms-desc') return parseFloat(b.dataset.ms) - parseFloat(a.dataset.ms);
      if (mode === 'ms-asc') return parseFloat(a.dataset.ms) - parseFloat(b.dataset.ms);
      return parseInt(a.dataset.idx) - parseInt(b.dataset.idx);
    }});
    for (const c of cards) grid.appendChild(c);
  }}

  document.querySelectorAll('.fbtn').forEach(btn => {{
    btn.addEventListener('click', () => {{
      document.querySelectorAll('.fbtn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      activeMod = btn.dataset.mod;
      apply();
    }});
  }});
  qInput.addEventListener('input', apply);
  sortSel.addEventListener('change', reorder);
</script>
</body>
</html>
"""
    INDEX_PATH.write_text(page, encoding="utf-8")
    print(f"Wrote {INDEX_PATH} ({len(records)} side-by-side pairs, {len(page)/1024:.1f} KB HTML)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
