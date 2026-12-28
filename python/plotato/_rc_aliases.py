"""Matplotlib rc key registry, aliases, and scalar parsing helpers."""

from __future__ import annotations

import logging

import ast

_LOGGER = logging.getLogger("plotato")

_MATPLOTLIB_RC_KEYS: tuple[str, ...] = (
    "agg.path.chunksize",
    "animation.bitrate",
    "animation.codec",
    "animation.convert_args",
    "animation.convert_path",
    "animation.embed_limit",
    "animation.ffmpeg_args",
    "animation.ffmpeg_path",
    "animation.frame_format",
    "animation.html",
    "animation.writer",
    "axes.autolimit_mode",
    "axes.axisbelow",
    "axes.edgecolor",
    "axes.facecolor",
    "axes.formatter.limits",
    "axes.formatter.min_exponent",
    "axes.formatter.offset_threshold",
    "axes.formatter.use_locale",
    "axes.formatter.use_mathtext",
    "axes.formatter.useoffset",
    "axes.grid",
    "axes.grid.axis",
    "axes.grid.which",
    "axes.labelcolor",
    "axes.labelpad",
    "axes.labelsize",
    "axes.labelweight",
    "axes.linewidth",
    "axes.prop_cycle",
    "axes.spines.bottom",
    "axes.spines.left",
    "axes.spines.right",
    "axes.spines.top",
    "axes.titlecolor",
    "axes.titlelocation",
    "axes.titlepad",
    "axes.titlesize",
    "axes.titleweight",
    "axes.titley",
    "axes.unicode_minus",
    "axes.xmargin",
    "axes.ymargin",
    "axes.zmargin",
    "axes3d.automargin",
    "axes3d.depthshade",
    "axes3d.depthshade_minalpha",
    "axes3d.grid",
    "axes3d.mouserotationstyle",
    "axes3d.snap_rotation",
    "axes3d.trackballborder",
    "axes3d.trackballsize",
    "axes3d.xaxis.panecolor",
    "axes3d.yaxis.panecolor",
    "axes3d.zaxis.panecolor",
    "backend",
    "rosti_messages",
    "backend_fallback",
    "boxplot.bootstrap",
    "boxplot.boxprops.color",
    "boxplot.boxprops.linestyle",
    "boxplot.boxprops.linewidth",
    "boxplot.capprops.color",
    "boxplot.capprops.linestyle",
    "boxplot.capprops.linewidth",
    "boxplot.flierprops.color",
    "boxplot.flierprops.linestyle",
    "boxplot.flierprops.linewidth",
    "boxplot.flierprops.marker",
    "boxplot.flierprops.markeredgecolor",
    "boxplot.flierprops.markeredgewidth",
    "boxplot.flierprops.markerfacecolor",
    "boxplot.flierprops.markersize",
    "boxplot.meanline",
    "boxplot.meanprops.color",
    "boxplot.meanprops.linestyle",
    "boxplot.meanprops.linewidth",
    "boxplot.meanprops.marker",
    "boxplot.meanprops.markeredgecolor",
    "boxplot.meanprops.markerfacecolor",
    "boxplot.meanprops.markersize",
    "boxplot.medianprops.color",
    "boxplot.medianprops.linestyle",
    "boxplot.medianprops.linewidth",
    "boxplot.notch",
    "boxplot.patchartist",
    "boxplot.showbox",
    "boxplot.showcaps",
    "boxplot.showfliers",
    "boxplot.showmeans",
    "boxplot.vertical",
    "boxplot.whiskerprops.color",
    "boxplot.whiskerprops.linestyle",
    "boxplot.whiskerprops.linewidth",
    "boxplot.whiskers",
    "contour.algorithm",
    "contour.corner_mask",
    "contour.linewidth",
    "contour.negative_linestyle",
    "date.autoformatter.day",
    "date.autoformatter.hour",
    "date.autoformatter.microsecond",
    "date.autoformatter.minute",
    "date.autoformatter.month",
    "date.autoformatter.second",
    "date.autoformatter.year",
    "date.converter",
    "date.epoch",
    "date.interval_multiples",
    "docstring.hardcopy",
    "errorbar.capsize",
    "errorbar.capthick",
    "errorbar.elinewidth",
    "figure.autolayout",
    "figure.constrained_layout.h_pad",
    "figure.constrained_layout.hspace",
    "figure.constrained_layout.use",
    "figure.constrained_layout.w_pad",
    "figure.constrained_layout.wspace",
    "figure.dpi",
    "figure.edgecolor",
    "figure.facecolor",
    "figure.figsize",
    "figure.frameon",
    "figure.hooks",
    "figure.labelsize",
    "figure.labelweight",
    "figure.max_open_warning",
    "figure.raise_window",
    "figure.subplot.bottom",
    "figure.subplot.hspace",
    "figure.subplot.left",
    "figure.subplot.right",
    "figure.subplot.top",
    "figure.subplot.wspace",
    "figure.titlesize",
    "figure.titleweight",
    "font.cursive",
    "font.enable_last_resort",
    "font.family",
    "font.fantasy",
    "font.monospace",
    "font.sans-serif",
    "font.serif",
    "font.size",
    "font.stretch",
    "font.style",
    "font.variant",
    "font.weight",
    "grid.alpha",
    "grid.color",
    "grid.linestyle",
    "grid.linewidth",
    "grid.major.alpha",
    "grid.major.color",
    "grid.major.linestyle",
    "grid.major.linewidth",
    "grid.minor.alpha",
    "grid.minor.color",
    "grid.minor.linestyle",
    "grid.minor.linewidth",
    "hatch.color",
    "hatch.linewidth",
    "hist.bins",
    "image.aspect",
    "image.cmap",
    "image.composite_image",
    "image.interpolation",
    "image.interpolation_stage",
    "image.lut",
    "image.origin",
    "image.resample",
    "interactive",
    "keymap.back",
    "keymap.copy",
    "keymap.forward",
    "keymap.fullscreen",
    "keymap.grid",
    "keymap.grid_minor",
    "keymap.help",
    "keymap.home",
    "keymap.pan",
    "keymap.quit",
    "keymap.quit_all",
    "keymap.save",
    "keymap.xscale",
    "keymap.yscale",
    "keymap.zoom",
    "legend.borderaxespad",
    "legend.borderpad",
    "legend.columnspacing",
    "legend.edgecolor",
    "legend.facecolor",
    "legend.fancybox",
    "legend.fontsize",
    "legend.framealpha",
    "legend.frameon",
    "legend.handleheight",
    "legend.handlelength",
    "legend.handletextpad",
    "legend.labelcolor",
    "legend.labelspacing",
    "legend.linewidth",
    "legend.loc",
    "legend.markerscale",
    "legend.numpoints",
    "legend.scatterpoints",
    "legend.shadow",
    "legend.title_fontsize",
    "lines.antialiased",
    "lines.color",
    "lines.dash_capstyle",
    "lines.dash_joinstyle",
    "lines.dashdot_pattern",
    "lines.dashed_pattern",
    "lines.dotted_pattern",
    "lines.linestyle",
    "lines.linewidth",
    "lines.marker",
    "lines.markeredgecolor",
    "lines.markeredgewidth",
    "lines.markerfacecolor",
    "lines.markersize",
    "lines.scale_dashes",
    "lines.solid_capstyle",
    "lines.solid_joinstyle",
    "macosx.window_mode",
    "markers.fillstyle",
    "mathtext.bf",
    "mathtext.bfit",
    "mathtext.cal",
    "mathtext.default",
    "mathtext.fallback",
    "mathtext.fontset",
    "mathtext.it",
    "mathtext.rm",
    "mathtext.sf",
    "mathtext.tt",
    "patch.antialiased",
    "patch.edgecolor",
    "patch.facecolor",
    "patch.force_edgecolor",
    "patch.linewidth",
    "path.effects",
    "path.simplify",
    "path.simplify_threshold",
    "path.sketch",
    "path.snap",
    "pcolor.shading",
    "pcolormesh.snap",
    "pdf.compression",
    "pdf.fonttype",
    "pdf.inheritcolor",
    "pdf.use14corefonts",
    "pgf.preamble",
    "pgf.rcfonts",
    "pgf.texsystem",
    "polaraxes.grid",
    "ps.distiller.res",
    "ps.fonttype",
    "ps.papersize",
    "ps.useafm",
    "ps.usedistiller",
    "savefig.bbox",
    "savefig.directory",
    "savefig.dpi",
    "savefig.edgecolor",
    "savefig.facecolor",
    "savefig.format",
    "savefig.orientation",
    "savefig.pad_inches",
    "savefig.transparent",
    "scatter.edgecolors",
    "scatter.marker",
    "svg.fonttype",
    "svg.hashsalt",
    "svg.id",
    "svg.image_inline",
    "text.antialiased",
    "text.color",
    "text.hinting",
    "text.hinting_factor",
    "text.kerning_factor",
    "text.language",
    "text.latex.engine",
    "text.latex.preamble",
    "text.parse_math",
    "text.usetex",
    "timezone",
    "tk.window_focus",
    "toolbar",
    "webagg.address",
    "webagg.open_in_browser",
    "webagg.port",
    "webagg.port_retries",
    "xaxis.labellocation",
    "xtick.alignment",
    "xtick.bottom",
    "xtick.color",
    "xtick.direction",
    "xtick.labelbottom",
    "xtick.labelcolor",
    "xtick.labelsize",
    "xtick.labeltop",
    "xtick.major.bottom",
    "xtick.major.pad",
    "xtick.major.size",
    "xtick.major.top",
    "xtick.major.width",
    "xtick.minor.bottom",
    "xtick.minor.ndivs",
    "xtick.minor.pad",
    "xtick.minor.size",
    "xtick.minor.top",
    "xtick.minor.visible",
    "xtick.minor.width",
    "xtick.top",
    "yaxis.labellocation",
    "ytick.alignment",
    "ytick.color",
    "ytick.direction",
    "ytick.labelcolor",
    "ytick.labelleft",
    "ytick.labelright",
    "ytick.labelsize",
    "ytick.left",
    "ytick.major.left",
    "ytick.major.pad",
    "ytick.major.right",
    "ytick.major.size",
    "ytick.major.width",
    "ytick.minor.left",
    "ytick.minor.ndivs",
    "ytick.minor.pad",
    "ytick.minor.right",
    "ytick.minor.size",
    "ytick.minor.visible",
    "ytick.minor.width",
    "ytick.right",
)


_RC_ALIASES: dict[str, str] = {
    "fontsize": "font.size",
    "font_size": "font.size",
    "text.fontsize": "font.size",
    "usetypst": "text.usetypst",
    "text_mode": "text.mode",
    "typst.preamble": "text.typst.preamble",
    "typst_preamble": "text.typst.preamble",
    "fontname": "font.family",
    "font.name": "font.family",
    "abc.loc": "abcloc",
    "abc_loc": "abcloc",
    "axes.grid": "grid",
    "axes.gridminor": "gridminor",
    "axes.grid.which": "grid.which",
    "axes.facecolor": "facecolor",
    "axes.cycle": "cycle",
    "axes.prop_cycle": "cycle",
    "axes.titlesize": "title.size",
    "axes.titlepad": "title.pad",
    "axes.titleweight": "title.weight",
    "axes.titlecolor": "title.color",
    "axes.labelsize": "label.size",
    "axes.labelpad": "label.pad",
    "axes.labelweight": "label.weight",
    "axes.labelcolor": "label.color",
    "axes.linewidth": "axes.linewidth",
    "axes.edgecolor": "axes.edgecolor",
    "cmap.sequential": "cmap",
    "colormap": "cmap",
    "figure.dpi": "dpi",
    "figure.theme": "theme",
    "figure.suptitle.size": "suptitle.size",
    "lines.linewidth": "linewidth",
    "lines.lw": "linewidth",
    "lw": "linewidth",
    "linestyle": "lines.linestyle",
    "ls": "lines.linestyle",
    "marker": "lines.marker",
    "markersize": "lines.markersize",
    "ms": "lines.markersize",
    "subplots.refwidth": "refwidth",
    "ref_width_in": "refwidth",
    "innerpad": "subplots.innerpad",
    "outerpad": "subplots.outerpad",
    "panelpad": "subplots.panelpad",
    "panelwidth": "subplots.panelwidth",
    "wspace": "subplots.wspace",
    "hspace": "subplots.hspace",
    "share": "subplots.share",
    "span": "subplots.span",
    "tight": "subplots.tight",
    "xmargin": "axes.xmargin",
    "ymargin": "axes.ymargin",
    "zerotrim": "formatter.zerotrim",
    "tick.direction": "tick.dir",
    "tick.length": "tick.len",
    "tick.size": "tick.len",
    "tick.minor.visible": "tick.minor",
    "xtick.major.direction": "xtick.direction",
    "ytick.major.direction": "ytick.direction",
    "grid.minor": "gridminor",
    "grid.minor.color": "gridminor.color",
    "grid.minor.alpha": "gridminor.alpha",
    "grid.minor.linewidth": "gridminor.linewidth",
    "grid.minor.linestyle": "gridminor.linestyle",
    "colorbar.inset.pad": "colorbar.insetpad",
    "colorbar.pad_em": "colorbar.pad",
    "land.facecolor": "land.color",
    "ocean.facecolor": "ocean.color",
    "coast.edgecolor": "coast.color",
    "borders.edgecolor": "borders.color",
    "rivers.edgecolor": "rivers.color",
}


# Propagate unified `tick.*`, `grid.*`, and `gridminor.*` writes to paired keys.
_TICK_PROPAGATION: dict[str, tuple[str, ...]] = {
    "tick.labelsize": ("xtick.labelsize", "ytick.labelsize"),
    "tick.labelcolor": ("xtick.labelcolor", "ytick.labelcolor"),
    "tick.color": ("xtick.color", "ytick.color"),
    "tick.dir": ("xtick.direction", "ytick.direction"),
    "tick.len": ("xtick.major.size", "ytick.major.size"),
    "tick.linewidth": ("tick.width", "xtick.major.width", "ytick.major.width"),
    "tick.width": ("tick.linewidth", "xtick.major.width", "ytick.major.width"),
    "tick.pad": ("tick.labelpad", "xtick.major.pad", "ytick.major.pad"),
    "tick.labelpad": ("tick.pad", "xtick.major.pad", "ytick.major.pad"),
    "tick.minor": ("xtick.minor.visible", "ytick.minor.visible"),
    "grid.width": ("grid.linewidth",),
    "grid.linewidth": ("grid.width",),
    "grid.style": ("grid.linestyle",),
    "grid.linestyle": ("grid.style",),
    "gridminor.width": ("gridminor.linewidth",),
    "gridminor.linewidth": ("gridminor.width",),
    "gridminor.style": ("gridminor.linestyle",),
    "gridminor.linestyle": ("gridminor.style",),
}


_FONT_SCALINGS: dict[str, float] = {
    "xx-small": 0.579,
    "x-small": 0.694,
    "small": 0.833,
    "smaller": 0.833,
    "medium": 1.0,
    "med-large": 1.1,
    "large": 1.2,
    "larger": 1.2,
    "x-large": 1.44,
    "xx-large": 1.728,
}


_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})


_MISSING = object()


_CANON_CACHE: dict[str, str] = {}


def _canonical_key(key: str) -> str:
    if type(key) is str:
        hit = _CANON_CACHE.get(key)
        if hit is not None:
            return hit
        stripped = key.strip()
        canon = _RC_ALIASES.get(stripped.lower(), stripped)
        if len(_CANON_CACHE) < 2048:
            _CANON_CACHE[key] = canon
        return canon
    if not isinstance(key, str):
        return key
    stripped = key.strip()
    return _RC_ALIASES.get(stripped.lower(), stripped)


def _strip_inline_comment(text: str) -> str:
    """Strip an unquoted trailing `# ...` comment while preserving hex colors like `#FFFFFF`."""
    in_quote: str | None = None
    escaped = False
    for i, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if in_quote is not None:
            if ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ("'", '"'):
            in_quote = ch
        elif ch == "#":
            if (i > 0 and text[i - 1].isspace()) or (
                i == 0 and (len(text) == 1 or text[1].isspace())
            ):
                return text[:i].rstrip()
    return text


def _parse_rc_scalar(raw: str) -> object:
    """Safely parse a YAML-like scalar or inline list value from an `ultraplotrc` file."""
    text = _strip_inline_comment(raw.strip())
    if text == "" or text.lower() in ("null", "none", "~"):
        return None
    low = text.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return ast.literal_eval(text)
    except (SyntaxError, TypeError, ValueError) as _exc:
        _LOGGER.debug(
            "_rc_aliases._parse_rc_scalar: suppressed %s: %s", type(_exc).__name__, _exc
        )
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_rc_scalar(part) for part in inner.split(",")]
    return text


def _format_rc_value(val: object) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return repr(val)
    if isinstance(val, tuple):
        return (
            "("
            + ", ".join(_format_rc_value(v) for v in val)
            + ("," if len(val) == 1 else "")
            + ")"
        )
    if isinstance(val, list):
        return "[" + ", ".join(_format_rc_value(v) for v in val) + "]"
    s = str(val)
    if (
        s == ""
        or any(ch in s for ch in (":", "#", "[", "]"))
        or s.lower() in ("true", "false", "null", "none")
    ):
        return repr(s)
    return s
