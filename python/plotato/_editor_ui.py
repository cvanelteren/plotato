"""Zero-dependency HTML/CSS studio shell for Plotato's interactive figure editor."""

from __future__ import annotations

from ._editor_ui_js import EDITOR_UI_JS_PART1
from ._editor_ui_js_api import EDITOR_UI_JS_PART2

EDITOR_UI_JS: str = EDITOR_UI_JS_PART1 + EDITOR_UI_JS_PART2

_EDITOR_CSS: str = """
:root {
  --bg: #f4f6f9;
  --surface: #ffffff;
  --surface-2: #f8fafc;
  --border: #e2e8f0;
  --border-strong: #cbd5e1;
  --ink: #0f172a;
  --muted: #64748b;
  --accent: #2563eb;
  --accent-hover: #1d4ed8;
  --accent-soft: rgba(37, 99, 235, 0.12);
  --ok-bg: #ecfdf5;
  --ok-ink: #047857;
  --warn-bg: #fffbeb;
  --warn-ink: #b45309;
  --err-bg: #fef2f2;
  --err-ink: #b91c1c;
  --diff-add-bg: #ecfdf5;
  --diff-add-ink: #065f46;
  --diff-del-bg: #fef2f2;
  --diff-del-ink: #991b1b;
  --diff-hunk-bg: #eff6ff;
  --diff-hunk-ink: #1d4ed8;
  --stage-grid: rgba(15, 23, 42, 0.045);
  --card-shadow: 0 12px 32px rgba(15, 23, 42, 0.08), 0 1px 3px rgba(15, 23, 42, 0.06);
}
:root[data-theme="dark"] {
  --bg: #0d1016;
  --surface: #151922;
  --surface-2: #1c222e;
  --border: #262e3d;
  --border-strong: #374151;
  --ink: #f1f5f9;
  --muted: #94a3b8;
  --accent: #60a5fa;
  --accent-hover: #3b82f6;
  --accent-soft: rgba(96, 165, 250, 0.16);
  --ok-bg: rgba(16, 185, 129, 0.16);
  --ok-ink: #6ee7b7;
  --warn-bg: rgba(245, 158, 11, 0.16);
  --warn-ink: #fcd34d;
  --err-bg: rgba(239, 68, 68, 0.18);
  --err-ink: #fca5a5;
  --diff-add-bg: rgba(16, 185, 129, 0.14);
  --diff-add-ink: #6ee7b7;
  --diff-del-bg: rgba(239, 68, 68, 0.14);
  --diff-del-ink: #fca5a5;
  --diff-hunk-bg: rgba(96, 165, 250, 0.14);
  --diff-hunk-ink: #93c5fd;
  --stage-grid: rgba(241, 245, 249, 0.045);
  --card-shadow: 0 16px 40px rgba(0, 0, 0, 0.45), 0 1px 3px rgba(0, 0, 0, 0.35);
}
* { box-sizing: border-box; }
html, body {
  margin: 0;
  padding: 0;
  height: 100%;
  background: var(--bg);
  color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
  font-size: 13px;
  -webkit-font-smoothing: antialiased;
}
.app {
  display: flex;
  flex-direction: column;
  height: 100vh;
  overflow: hidden;
}
.topbar {
  height: 50px;
  flex-shrink: 0;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 14px;
  gap: 12px;
}
.brand-group {
  display: flex;
  align-items: center;
  gap: 10px;
  min-width: 0;
}
.brand {
  font-weight: 700;
  font-size: 13px;
  letter-spacing: -0.01em;
  display: inline-flex;
  align-items: center;
  gap: 7px;
}
.brand-mark {
  width: 18px;
  height: 18px;
  border-radius: 5px;
  background: var(--accent);
  color: #ffffff;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 11px;
  font-weight: 800;
}
.script-name {
  font-family: "JetBrains Mono", "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 12px;
  color: var(--muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.actions {
  display: flex;
  align-items: center;
  gap: 6px;
}
.btn {
  appearance: none;
  border: 1px solid var(--border-strong);
  background: var(--surface);
  color: var(--ink);
  border-radius: 6px;
  padding: 6px 10px;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  transition: background 0.12s, border-color 0.12s, opacity 0.12s;
}
.btn:hover:not(:disabled) {
  background: var(--surface-2);
  border-color: var(--accent);
}
.btn:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}
.btn-primary {
  background: var(--accent);
  border-color: var(--accent);
  color: #ffffff;
}
.btn-primary:hover:not(:disabled) {
  background: var(--accent-hover);
  border-color: var(--accent-hover);
}
.pill {
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
}
.pill-ok { background: var(--ok-bg); color: var(--ok-ink); }
.pill-warn { background: var(--warn-bg); color: var(--warn-ink); }
.badge-count {
  min-width: 17px;
  height: 17px;
  padding: 0 5px;
  border-radius: 999px;
  background: var(--accent);
  color: #ffffff;
  font-size: 10px;
  font-weight: 700;
  align-items: center;
  justify-content: center;
}
.reload-banner {
  background: var(--warn-bg);
  color: var(--warn-ink);
  border-bottom: 1px solid var(--border);
  padding: 6px 14px;
  display: none;
  align-items: center;
  justify-content: space-between;
  font-size: 12px;
}
.workspace {
  flex: 1;
  min-height: 0;
  display: flex;
  overflow: hidden;
}
.main-col {
  flex: 1;
  min-width: 0;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}
.stage-wrap {
  flex: 1;
  min-height: 0;
  overflow: auto;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 24px;
  background-image:
    linear-gradient(to right, var(--stage-grid) 1px, transparent 1px),
    linear-gradient(to bottom, var(--stage-grid) 1px, transparent 1px);
  background-size: 20px 20px;
}
.stage-card {
  position: relative;
  background: #ffffff;
  border: 1px solid var(--border);
  border-radius: 10px;
  box-shadow: var(--card-shadow);
  width: min(92%, 820px);
  overflow: hidden;
}
#svg-mount {
  width: 100%;
  display: block;
  user-select: none;
}
#hit-layer {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  overflow: visible;
}
.hit-group { cursor: pointer; }
.hit-group.draggable { cursor: grab; }
.hit-group.draggable:active { cursor: grabbing; }
.hit-rect {
  fill: transparent;
  stroke: transparent;
  stroke-width: 1;
  transition: stroke 0.1s, fill 0.1s;
}
.hit-group:hover .hit-rect {
  stroke: #2563eb;
  stroke-dasharray: 3 2;
  fill: rgba(37, 99, 235, 0.07);
}
.hit-group.dirty .hit-rect {
  stroke: #d97706;
  stroke-dasharray: 2 2;
}
.hit-group.selected .hit-rect {
  stroke: #2563eb;
  stroke-dasharray: none;
  stroke-width: 1.4;
  fill: rgba(37, 99, 235, 0.10);
}
.drag-handle {
  fill: #2563eb;
  stroke: #ffffff;
  stroke-width: 1;
}
.anno-guide {
  stroke: rgba(37, 99, 235, 0.45);
  stroke-width: 0.9;
  stroke-dasharray: 2 2;
  opacity: 0;
}
.anno-target {
  fill: #2563eb;
  stroke: #ffffff;
  stroke-width: 0.8;
  opacity: 0;
}
.hit-group.selected .anno-guide,
.hit-group.selected .anno-target,
.hit-group:hover .anno-guide {
  opacity: 1;
}
.inspector {
  width: 320px;
  flex-shrink: 0;
  background: var(--surface);
  border-left: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  overflow: hidden;
}
.panel-section {
  padding: 12px 14px;
  border-bottom: 1px solid var(--border);
}
.section-title {
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
  margin-bottom: 8px;
}
.artist-list {
  display: flex;
  flex-direction: column;
  gap: 4px;
  max-height: 220px;
  overflow-y: auto;
}
.artist-row {
  appearance: none;
  border: 1px solid transparent;
  background: transparent;
  color: var(--ink);
  border-radius: 6px;
  padding: 5px 7px;
  display: flex;
  align-items: center;
  gap: 7px;
  cursor: pointer;
  text-align: left;
  font-size: 12px;
}
.artist-row:hover { background: var(--surface-2); }
.artist-row.active {
  background: var(--accent-soft);
  border-color: var(--accent);
}
.artist-row.dirty .artist-summary { font-weight: 600; }
.kind-pill {
  font-family: "JetBrains Mono", monospace;
  font-size: 9.5px;
  font-weight: 700;
  padding: 2px 5px;
  border-radius: 4px;
  background: var(--surface-2);
  border: 1px solid var(--border);
  color: var(--muted);
  flex-shrink: 0;
}
.artist-summary {
  flex: 1;
  min-width: 0;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.tag {
  font-family: "JetBrains Mono", monospace;
  font-size: 10px;
  padding: 1px 5px;
  border-radius: 4px;
  flex-shrink: 0;
}
.tag-code { background: var(--ok-bg); color: var(--ok-ink); }
.tag-sidecar { background: var(--warn-bg); color: var(--warn-ink); }
.inspector-scroll {
  flex: 1;
  overflow-y: auto;
  padding: 12px 14px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.inspector-empty {
  color: var(--muted);
  font-size: 12px;
  padding: 12px 0;
}
.inspector-form {
  display: none;
  flex-direction: column;
  gap: 10px;
}
.field-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.field-id {
  font-family: "JetBrains Mono", monospace;
  font-size: 12px;
  font-weight: 600;
}
.field-kind {
  font-size: 11px;
  color: var(--muted);
}
.field {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.field > span {
  font-size: 11px;
  font-weight: 600;
  color: var(--muted);
}
.field input[type="text"],
.field input[type="number"],
.field select {
  width: 100%;
  background: var(--surface-2);
  color: var(--ink);
  border: 1px solid var(--border-strong);
  border-radius: 6px;
  padding: 6px 8px;
  font-size: 12px;
  font-family: inherit;
}
.field input:focus,
.field select:focus {
  outline: none;
  border-color: var(--accent);
}
.field-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
}
.color-row {
  display: flex;
  align-items: center;
  gap: 6px;
}
.color-row input[type="color"] {
  width: 30px;
  height: 28px;
  padding: 1px;
  border: 1px solid var(--border-strong);
  border-radius: 5px;
  background: var(--surface-2);
  cursor: pointer;
}
.seg-group {
  display: flex;
  border: 1px solid var(--border-strong);
  border-radius: 6px;
  overflow: hidden;
}
.seg-btn {
  flex: 1;
  border: none;
  background: var(--surface-2);
  color: var(--ink);
  padding: 5px 4px;
  font-size: 11px;
  cursor: pointer;
}
.seg-btn + .seg-btn { border-left: 1px solid var(--border); }
.seg-btn.active {
  background: var(--accent);
  color: #ffffff;
  font-weight: 600;
}
.provenance-box {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 7px;
  padding: 9px 10px;
  font-size: 11.5px;
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.prov-line code {
  font-family: "JetBrains Mono", monospace;
  font-size: 11px;
}
.diag-item {
  font-size: 11px;
  padding: 4px 6px;
  border-radius: 5px;
  line-height: 1.35;
}
.diag-code { background: var(--ok-bg); color: var(--ok-ink); }
.diag-sidecar { background: var(--warn-bg); color: var(--warn-ink); }
.diff-drawer {
  height: 0;
  flex-shrink: 0;
  background: var(--surface);
  border-top: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  overflow: hidden;
  transition: height 0.16s ease;
}
.diff-drawer.open { height: 268px; }
.diff-head {
  height: 36px;
  flex-shrink: 0;
  padding: 0 14px;
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 12px;
  font-weight: 600;
}
.diff-body {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 10px 14px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.diff-empty { color: var(--muted); font-size: 12px; }
.diff-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
  gap: 10px;
  flex-shrink: 0;
}
.diff-card {
  border: 1px solid var(--border);
  border-radius: 7px;
  overflow: hidden;
  flex-shrink: 0;
}
.diff-card-head {
  background: var(--surface-2);
  padding: 5px 10px;
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 11.5px;
}
.diff-card-head .muted { color: var(--muted); }
.diff-code {
  margin: 0;
  padding: 6px 0;
  font-family: "JetBrains Mono", "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 11.5px;
  line-height: 1.45;
  overflow-x: auto;
}
.diff-code > div { padding: 0 10px; white-space: pre; }
.diff-add { background: var(--diff-add-bg); color: var(--diff-add-ink); }
.diff-del { background: var(--diff-del-bg); color: var(--diff-del-ink); }
.diff-hunk { background: var(--diff-hunk-bg); color: var(--diff-hunk-ink); }
.diff-file { color: var(--muted); font-weight: 600; }
.diff-notes { display: flex; flex-direction: column; gap: 4px; }
.drag-hud {
  position: fixed;
  display: none;
  pointer-events: none;
  z-index: 50;
  background: #0f172a;
  color: #f8fafc;
  font-family: "JetBrains Mono", monospace;
  font-size: 11px;
  padding: 4px 8px;
  border-radius: 5px;
  box-shadow: 0 4px 14px rgba(0, 0, 0, 0.28);
}
.toast {
  position: fixed;
  right: 16px;
  bottom: 16px;
  z-index: 60;
  padding: 8px 12px;
  border-radius: 7px;
  font-size: 12px;
  font-weight: 500;
  background: var(--surface);
  color: var(--ink);
  border: 1px solid var(--border-strong);
  box-shadow: var(--card-shadow);
  opacity: 0;
  transform: translateY(8px);
  pointer-events: none;
  transition: opacity 0.15s, transform 0.15s;
}
.toast.show { opacity: 1; transform: translateY(0); }
.toast.ok { border-color: var(--ok-ink); color: var(--ok-ink); }
.toast.error { border-color: var(--err-ink); color: var(--err-ink); }
.pair-overlay {
  position: fixed;
  inset: 0;
  z-index: 80;
  background: rgba(15, 23, 42, 0.52);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 16px;
}
.pair-card {
  width: min(380px, 100%);
  background: var(--surface);
  border: 1px solid var(--border-strong);
  border-radius: 10px;
  padding: 18px;
  box-shadow: var(--card-shadow);
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.pair-card h2 { margin: 0; font-size: 15px; }
.pair-card p { margin: 0; font-size: 12px; color: var(--muted); line-height: 1.45; }
.pair-err { color: var(--err-ink); font-size: 11.5px; min-height: 16px; }
"""


def render_editor_html(*, title: str = "Plotato Studio Editor") -> str:
    """Render the self-contained interactive editor HTML page with zero external CDN dependencies.

    No reusable bearer token is embedded in the document or launch URL; the
    browser pairs once via ``POST /api/pair`` and stores the session token
    strictly in page memory.

    Parameters
    ----------
    title : str, default "Plotato Studio Editor"
        HTML document title displayed in the browser tab.

    Returns
    -------
    str
        Complete UTF-8 HTML5 document string.
    """
    safe_title = (
        str(title).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{safe_title}</title>
<style>{_EDITOR_CSS}</style>
</head>
<body>
<div id="pair-overlay" class="pair-overlay">
  <form id="pair-form" class="pair-card">
    <h2>Pair Plotato Studio Session</h2>
    <p>Enter the one-time pairing code printed by your local Python session to authorize this browser tab.</p>
    <input id="pair-code-input" type="password" autocomplete="off" placeholder="One-time pairing code">
    <div id="pair-err" class="pair-err"></div>
    <button id="btn-pair" class="btn btn-primary" type="submit">Connect Session</button>
  </form>
</div>
<div class="app">
  <header class="topbar">
    <div class="brand-group">
      <div class="brand"><span class="brand-mark">P</span><span>Plotato Edit</span></div>
      <span id="script-label" class="script-name">Interactive Figure</span>
      <span id="status-badge" class="pill pill-ok">Clean</span>
    </div>
    <div class="actions">
      <button id="btn-resync" class="btn" type="button" style="display:none">Resync</button>
      <button id="btn-diff" class="btn" type="button">Diff Preview <span id="diff-badge" class="badge-count" style="display:none">0</span></button>
      <button id="btn-reset" class="btn" type="button" disabled>Reset</button>
      <button id="btn-undo" class="btn" type="button" disabled>Undo Last Save</button>
      <button id="btn-save-sidecar" class="btn" type="button" disabled>Save Tweaks Sidecar</button>
      <button id="btn-save-code" class="btn btn-primary" type="button" disabled>Save to Code</button>
      <button id="btn-theme" class="btn" type="button">Dark</button>
      <button id="btn-close" class="btn" type="button">Close</button>
    </div>
  </header>
  <div id="reload-banner" class="reload-banner">
    <span>Source script changed on disk.</span>
    <button id="btn-reload" class="btn" type="button">Reload Figure</button>
  </div>
  <div class="workspace">
    <div class="main-col">
      <div class="stage-wrap">
        <div id="stage-card" class="stage-card">
          <div id="svg-mount"></div>
          <svg id="hit-layer" xmlns="http://www.w3.org/2000/svg"></svg>
        </div>
      </div>
      <section id="diff-drawer" class="diff-drawer" aria-label="Live Diff Preview">
        <div class="diff-head">
          <span>Live Unified Diff Preview</span>
          <button id="btn-close-diff" class="btn" type="button">Hide</button>
        </div>
        <div id="diff-body" class="diff-body"></div>
      </section>
    </div>
    <aside class="inspector" aria-label="Artist Inspector">
      <div class="panel-section">
        <div class="section-title">Tracked Artists</div>
        <div id="artist-list" class="artist-list"></div>
      </div>
      <div class="inspector-scroll">
        <div class="section-title">Inspector</div>
        <div id="inspector-empty" class="inspector-empty">Select a label, title, annotation, axis limit, or legend to edit.</div>
        <div id="inspector-form" class="inspector-form"></div>
        <div id="provenance-box" class="provenance-box"></div>
      </div>
    </aside>
  </div>
</div>
<div id="drag-hud" class="drag-hud"></div>
<div id="toast" class="toast"></div>
<script>{EDITOR_UI_JS}</script>
</body>
</html>
"""
