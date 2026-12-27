"""Animation runtime JS, SVG ID scoping, and AnimationWidget wrapper."""

from __future__ import annotations

import math
import re

_DEFAULT_VIDEO_CODECS: dict[str, str] = {
    ".mp4": "libx264",
    ".mov": "libx264",
    ".mkv": "libx264",
    ".avi": "libx264",
    ".webm": "libvpx-vp9",
    ".apng": "apng",
}


_YUV420P_CODECS = frozenset(
    {
        "libx264",
        "h264",
        "libx265",
        "hevc",
        "libvpx-vp9",
        "vp9",
        "libvpx",
        "mpeg4",
    }
)


_VIDEO_EXTENSIONS = frozenset(_DEFAULT_VIDEO_CODECS.keys())


_SAFE_CSS_DIM_RE = re.compile(
    r"^(?:auto|inherit|initial|fit-content|max-content|min-content|"
    r"\d+(?:\.\d+)?(?:px|%|em|rem|vw|vh|vmin|vmax|pt|pc|cm|mm|in|ch|ex))$",
    re.IGNORECASE,
)


_SVG_ID_ATTR_RE = re.compile(r'\bid="([^"]+)"')


_SVG_URL_REF_RE = re.compile(r'url\(#([^)\s"\']+?)\)')


_SVG_HREF_REF_RE = re.compile(r'(\b(?:xlink:)?href=")#([^"]+)"')


def _format_anim_css_dim(
    value: float | str | None, *, name: str = "dimension"
) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"Invalid CSS {name}: boolean values are not allowed")
    if isinstance(value, (int, float)):
        fval = float(value)
        if not math.isfinite(fval) or fval <= 0:
            raise ValueError(
                f"Invalid CSS {name}: must be positive and finite, got {value!r}"
            )
        return f"{fval:g}px"
    s = str(value).strip()
    if not s:
        return None
    if not _SAFE_CSS_DIM_RE.match(s):
        raise ValueError(
            f"Invalid CSS {name} {value!r}; expected a positive number or safe CSS length"
        )
    return s


def _escape_json_for_script(raw_json: str) -> str:
    return (
        raw_json.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _scope_svg_ids(svg_str: str, prefix: str) -> str:
    ids = set(_SVG_ID_ATTR_RE.findall(svg_str))
    if not ids:
        return svg_str

    def _repl_id(match: re.Match[str]) -> str:
        val = match.group(1)
        if val.startswith(prefix):
            return match.group(0)
        return f'id="{prefix}{val}"'

    def _repl_url(match: re.Match[str]) -> str:
        val = match.group(1)
        if val in ids and not val.startswith(prefix):
            return f"url(#{prefix}{val})"
        return match.group(0)

    def _repl_href(match: re.Match[str]) -> str:
        val = match.group(2)
        if val in ids and not val.startswith(prefix):
            return f'{match.group(1)}#{prefix}{val}"'
        return match.group(0)

    out = _SVG_ID_ATTR_RE.sub(_repl_id, svg_str)
    out = _SVG_URL_REF_RE.sub(_repl_url, out)
    out = _SVG_HREF_REF_RE.sub(_repl_href, out)
    return out


_ANIMATION_RUNTIME_JS: str = r"""window.__plotatoInitAnimation = window.__plotatoInitAnimation || function (rootId) {
  let root = null;
  let dataEl = null;
  if (typeof rootId === "string") {
    root = document.getElementById(rootId);
    dataEl = document.getElementById(rootId + "-data") || (root && root.querySelector ? root.querySelector('script[type="application/json"]') : null);
  } else if (rootId && typeof rootId === "object") {
    root = rootId;
    dataEl = root.querySelector ? root.querySelector('script[type="application/json"]') : null;
  }
  if (!root || !dataEl) return null;
  if (root.dataset && root.dataset.plotatoAnimInit === "1") {
    return typeof root.__plotatoAnimDispose === "function" ? root.__plotatoAnimDispose : null;
  }
  if (root.dataset) root.dataset.plotatoAnimInit = "1";

  let cfg;
  try { cfg = JSON.parse(dataEl.textContent || "{}"); } catch (_) { return null; }
  const frames = Array.isArray(cfg.frames) ? cfg.frames : [];
  if (frames.length === 0) return null;

  const format = cfg.format === "svg" ? "svg" : "png";
  const baseFps = (Number.isFinite(cfg.fps) && cfg.fps > 0) ? cfg.fps : 20;
  let loopMode = (cfg.loop_mode === "once" || cfg.loop_mode === "reflect") ? cfg.loop_mode : "loop";
  let speed = 1;
  let idx = 0;
  let direction = 1;
  let playing = !!cfg.autoplay;
  let timerId = null;

  const stage = root.querySelector('[data-mp-anim-stage="1"]');
  const imgEl = root.querySelector('[data-mp-anim-img="1"]');
  const playBtn = root.querySelector('[data-mp-anim-action="play"]');
  const prevBtn = root.querySelector('[data-mp-anim-action="prev"]');
  const nextBtn = root.querySelector('[data-mp-anim-action="next"]');
  const loopBtn = root.querySelector('[data-mp-anim-action="loop-mode"]');
  const slider = root.querySelector('[data-mp-anim-slider="1"]');
  const speedSel = root.querySelector('[data-mp-anim-speed="1"]');
  const counterEl = root.querySelector('[data-mp-anim-counter="1"]');

  function formatLoopLabel(mode) {
    if (mode === "once") return "Once";
    if (mode === "reflect") return "Reflect";
    return "Loop";
  }

  function updateLoopButton() {
    if (!loopBtn) return;
    loopBtn.setAttribute("data-mp-loop-mode", loopMode);
    loopBtn.textContent = formatLoopLabel(loopMode);
  }

  function updatePlayButton() {
    if (!playBtn) return;
    playBtn.textContent = playing ? "Pause" : "Play";
    playBtn.setAttribute("aria-pressed", playing ? "true" : "false");
  }

  function renderFrame(targetIdx) {
    const n = frames.length;
    idx = Math.max(0, Math.min(n - 1, targetIdx));
    if (format === "svg") {
      if (stage) stage.innerHTML = frames[idx];
    } else if (imgEl) {
      imgEl.src = frames[idx];
    }
    if (slider) slider.value = String(idx);
    if (counterEl) {
      const secs = (idx / baseFps).toFixed(2);
      counterEl.textContent = "Frame " + (idx + 1) + " / " + n + " \u00b7 " + secs + "s";
    }
    root.setAttribute("data-mp-current-frame", String(idx));
  }

  function stopTimer() {
    if (timerId !== null) {
      clearInterval(timerId);
      timerId = null;
    }
  }

  function advanceTick() {
    if (root && root.isConnected === false) {
      playing = false;
      stopTimer();
      return;
    }
    const n = frames.length;
    if (n <= 1) {
      playing = false;
      stopTimer();
      updatePlayButton();
      return;
    }
    if (loopMode === "loop") {
      renderFrame((idx + 1) % n);
    } else if (loopMode === "once") {
      if (idx + 1 >= n) {
        playing = false;
        stopTimer();
        updatePlayButton();
        return;
      }
      renderFrame(idx + 1);
    } else {
      // reflect (palindrome)
      let next = idx + direction;
      if (next >= n) {
        direction = -1;
        next = Math.max(0, n - 2);
      } else if (next < 0) {
        direction = 1;
        next = Math.min(n - 1, 1);
      }
      renderFrame(next);
    }
  }

  function startTimer() {
    stopTimer();
    const effFps = Math.max(0.1, baseFps * speed);
    const delayMs = Math.max(10, Math.round(1000 / effFps));
    timerId = setInterval(advanceTick, delayMs);
  }

  function setPlaying(nextPlay) {
    playing = !!nextPlay;
    if (playing) {
      if (loopMode === "once" && idx >= frames.length - 1) {
        renderFrame(0);
      }
      startTimer();
    } else {
      stopTimer();
    }
    updatePlayButton();
  }

  function stepBy(delta) {
    setPlaying(false);
    const n = frames.length;
    if (loopMode === "loop") {
      renderFrame(((idx + delta) % n + n) % n);
    } else {
      renderFrame(Math.max(0, Math.min(n - 1, idx + delta)));
    }
  }

  if (playBtn) {
    playBtn.addEventListener("click", function () {
      setPlaying(!playing);
    });
  }
  if (prevBtn) {
    prevBtn.addEventListener("click", function () {
      stepBy(-1);
    });
  }
  if (nextBtn) {
    nextBtn.addEventListener("click", function () {
      stepBy(1);
    });
  }
  if (loopBtn) {
    loopBtn.addEventListener("click", function () {
      if (loopMode === "loop") loopMode = "once";
      else if (loopMode === "once") loopMode = "reflect";
      else loopMode = "loop";
      direction = 1;
      updateLoopButton();
    });
  }
  if (slider) {
    slider.addEventListener("input", function () {
      setPlaying(false);
      renderFrame(parseInt(slider.value, 10) || 0);
    });
  }
  if (speedSel) {
    speedSel.addEventListener("change", function () {
      const parsed = parseFloat(speedSel.value);
      speed = (Number.isFinite(parsed) && parsed > 0) ? parsed : 1;
      if (playing) startTimer();
    });
  }

  // Scoped keyboard shortcuts on focused player container (zero global document listeners).
  function onRootKeyDown(e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target && e.target.tagName === "SELECT") return;
    if (e.key === " " || e.code === "Space") {
      e.preventDefault();
      setPlaying(!playing);
    } else if (e.key === "ArrowLeft") {
      if (e.target === slider) return;
      e.preventDefault();
      stepBy(-1);
    } else if (e.key === "ArrowRight") {
      if (e.target === slider) return;
      e.preventDefault();
      stepBy(1);
    } else if (e.key === "Home") {
      e.preventDefault();
      setPlaying(false);
      renderFrame(0);
    } else if (e.key === "End") {
      e.preventDefault();
      setPlaying(false);
      renderFrame(frames.length - 1);
    }
  }
  root.addEventListener("keydown", onRootKeyDown);

  updateLoopButton();
  renderFrame(0);
  if (playing) {
    startTimer();
  }
  updatePlayButton();

  function dispose() {
    stopTimer();
    root.removeEventListener("keydown", onRootKeyDown);
    if (root.dataset) root.dataset.plotatoAnimInit = "0";
  }
  root.__plotatoAnimDispose = dispose;
  root.__plotatoAnimGoTo = function (frameIndex) {
    setPlaying(false);
    renderFrame(frameIndex);
  };
  return dispose;
};
if (Array.isArray(window.__plotatoAnimQueue)) {
  var aq = window.__plotatoAnimQueue.splice(0);
  for (var ai = 0; ai < aq.length; ai++) {
    window.__plotatoInitAnimation(aq[ai]);
  }
}
"""


def animation_runtime_js() -> str:
    """Return the shared zero-dependency JavaScript runtime defining ``window.__plotatoInitAnimation``.

    Include once on multi-animation web pages when calling ``anim.to_embed_html(include_js=False)``.

    Returns
    -------
    str
        JavaScript source code initializing Plotato's interactive HTML5 frame scrubber player.

    Examples
    --------
    >>> import plotato as plt
    >>> js = plt.animation_runtime_js()
    >>> assert "__plotatoInitAnimation" in js
    """
    return _ANIMATION_RUNTIME_JS


def animation_script_tag() -> str:
    """Return a ready-to-paste ``<script>`` tag containing Plotato's shared animation player JS runtime.

    Returns
    -------
    str
        HTML ``<script>...</script>`` element wrapping :func:`animation_runtime_js`.

    Examples
    --------
    >>> import plotato as plt
    >>> tag = plt.animation_script_tag()
    >>> js = plt.animation_runtime_js()
    >>> assert tag.startswith("<script>") and js.strip() in tag and tag.endswith("</script>")
    """
    return f"<script>\n{_ANIMATION_RUNTIME_JS.strip()}\n</script>"


class AnimationWidget:
    """Self-contained interactive HTML5 frame scrubber display wrapper for notebooks and web apps.

    Parameters
    ----------
    html : str
        Self-contained HTML fragment emitted by ``to_embed_html()`` or ``to_jshtml()``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.animation import AnimationWidget
    >>> x = np.linspace(0.0, 2.0 * np.pi, 40)
    >>> frames = []
    >>> for phase in (0.0, 0.8, 1.6):
    ...     fig, ax = plt.subplots(figsize=(3.5, 2.2))
    ...     ax.plot(x, np.sin(x + phase))
    ...     frames.append(fig)
    >>> widget = plt.Animation(frames, fps=10.0).to_widget(format="svg")
    >>> assert isinstance(widget, AnimationWidget) and "plotato-anim-embed" in widget.html_content
    """

    def __init__(self, html: str) -> None:
        self.html: str = html

    @property
    def html_content(self) -> str:
        """Raw HTML markup string rendered by this interactive animation widget."""
        return self.html

    def _repr_html_(self) -> str:
        return self.html
