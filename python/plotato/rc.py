"""UltraPlot-style global runtime configuration (`rc`) for Plotato."""

from __future__ import annotations

import ast
import os
from collections.abc import Iterator, Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any

_DEFAULT_RC: dict[str, Any] = {
    # Core theme, figure & layout (exact Plotato shipped defaults preserved)
    "theme": "ultraplot",
    "dpi": 150.0,
    "figure.facecolor": "#FFFFFF",
    "figure.edgecolor": "#FFFFFF",
    "figure.autolayout": False,
    "figure.margin": 0.05,
    "figure.titlesize": 10.8,
    "figure.titleweight": "bold",
    "refwidth": 2.7,
    "subplots.innerpad": 1.0,
    "subplots.outerpad": 0.5,
    "subplots.panelpad": 0.5,
    "subplots.panelwidth": 0.5,
    "subplots.wspace": None,
    "subplots.hspace": None,
    "subplots.share": "auto",
    "subplots.span": False,
    "subplots.tight": True,
    # Fonts & text
    "font.family": "TeX Gyre Heros",
    "font.sans-serif": [
        "TeX Gyre Heros",
        "DejaVu Sans",
        "Helvetica",
        "Arial",
        "sans-serif",
    ],
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "font.monospace": ["DejaVu Sans Mono", "Courier New", "monospace"],
    "font.size": 9.0,
    "font.weight": "normal",
    # Titles & suptitles
    "title.size": 10.0,
    "title.pad": 5.0,
    "title.weight": "normal",
    "title.color": "#000000",
    "title.loc": "center",
    "title.bbox": False,
    "title.border": True,
    "title.borderwidth": 1.5,
    "suptitle.size": 10.8,
    "suptitle.pad": 5.0,
    "suptitle.weight": "bold",
    "suptitle.color": "#000000",
    # Axis labels
    "label.size": 9.0,
    "label.pad": 4.0,
    "label.weight": "normal",
    "label.color": "#000000",
    # Subplot a-b-c labels
    "abc": False,
    "abcloc": "l",
    "abc.size": 10.0,
    "abc.weight": "bold",
    "abc.color": "#000000",
    "abc.border": True,
    "abc.borderwidth": 1.5,
    "abc.bbox": False,
    "abc.titlepad": 4.0,
    # Axes & spines
    "facecolor": "#FFFFFF",
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.6,
    "axes.xmargin": 0.05,
    "axes.ymargin": 0.05,
    "axes.autolimit_mode": "data",
    "axes.axisbelow": True,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.spines.bottom": True,
    "axes.spines.left": True,
    "axes.formatter.use_mathtext": False,
    "axes.formatter.limits": [-5, 6],
    # Major & minor grid
    "grid": True,
    "grid.which": "major",
    "grid.color": "#000000",
    "grid.alpha": 0.10,
    "grid.linewidth": 0.6,
    "grid.linestyle": "-",
    "gridminor": False,
    "gridminor.color": "#000000",
    "gridminor.alpha": 0.05,
    "gridminor.linewidth": 0.3,
    "gridminor.linestyle": "-",
    # Unified ticks & per-axis ticks
    "tick.labelsize": 8.6,
    "tick.labelcolor": "#000000",
    "tick.color": "#000000",
    "tick.dir": "out",
    "tick.len": 4.0,
    "tick.lenratio": 0.5,
    "tick.linewidth": 0.6,
    "tick.pad": 2.0,
    "tick.minor": True,
    "xtick.labelsize": 8.6,
    "xtick.color": "#000000",
    "xtick.direction": "out",
    "xtick.major.size": 4.0,
    "xtick.minor.size": 2.0,
    "xtick.major.width": 0.6,
    "xtick.minor.width": 0.48,
    "xtick.major.pad": 2.0,
    "xtick.minor.visible": True,
    "xtick.top": False,
    "xtick.bottom": True,
    "ytick.labelsize": 8.6,
    "ytick.color": "#000000",
    "ytick.direction": "out",
    "ytick.major.size": 4.0,
    "ytick.minor.size": 2.0,
    "ytick.major.width": 0.6,
    "ytick.minor.width": 0.48,
    "ytick.major.pad": 2.0,
    "ytick.minor.visible": True,
    "ytick.left": True,
    "ytick.right": False,
    # Lines, markers, patches & hatching
    "linewidth": 1.5,
    "lines.linestyle": "-",
    "lines.marker": "None",
    "lines.markersize": 4.2,
    "lines.markeredgewidth": 1.0,
    "lines.solid_capstyle": "round",
    "patch.linewidth": 0.6,
    "patch.edgecolor": "#000000",
    "patch.facecolor": "C0",
    "hatch.color": "#000000",
    "hatch.linewidth": 0.6,
    # Legend
    "legend.frameon": True,
    "legend.framealpha": 0.8,
    "legend.edgecolor": "#000000",
    "legend.facecolor": "#FFFFFF",
    "legend.fontsize": 8.6,
    "legend.title_fontsize": 9.0,
    "legend.loc": "best",
    "legend.borderpad": 0.4,
    "legend.handlelength": 1.6,
    # Colorbar
    "colorbar.width": 0.2,
    "colorbar.length": 1.0,
    "colorbar.pad": 1.22,
    "colorbar.insetpad": 0.7,
    "colorbar.extend": 1.3,
    "colorbar.frameon": True,
    "colorbar.framealpha": 0.8,
    "colorbar.grid": False,
    "colorbar.loc": "r",
    # Colormaps & cycles
    "cmap": "Fire",
    "cmap.diverging": "BuRd",
    "cmap.cyclic": "twilight",
    "cmap.qualitative": "colorblind10",
    "cmap.discrete": None,
    "cmap.lut": 256,
    "cycle": "colorblind",
    # Formatter & locator defaults
    "formatter.zerotrim": True,
    "formatter.limits": [-5, 6],
    "formatter.precision": None,
    "formatter.timerotation": "vertical",
    "locator.nbins": 7,
    # Geographic features & gridlines
    "geo.extent": "globe",
    "geo.round": True,
    "geo.lon0": 0.0,
    "geo.lat0": 0.0,
    "coast": False,
    "coast.color": "#000000",
    "coast.linewidth": 0.6,
    "borders": False,
    "borders.color": "#000000",
    "borders.linewidth": 0.5,
    "rivers": False,
    "rivers.color": "#1f77b4",
    "rivers.linewidth": 0.5,
    "land": False,
    "land.color": "#eae4d8",
    "ocean": False,
    "ocean.color": "#cfe5f5",
    "lakes": False,
    "lakes.color": "#cfe5f5",
    "grid.lonstep": 30.0,
    "grid.latstep": 30.0,
    "grid.labels": False,
    "grid.dms": False,
    # Extended UltraPlot parameters
    "abc.bboxalpha": 0.5,
    "abc.bboxcolor": "white",
    "abc.bboxpad": None,
    "abc.bboxstyle": "square",
    "autoformat": True,
    "axes.alpha": None,
    "axes.inbounds": True,
    "axes.margin": 0.05,
    "axes.sticky_edges": True,
    "bar.bar_labels": False,
    "borders.alpha": None,
    "borders.rasterized": False,
    "borders.zorder": 2.0,
    "bottomlabel.color": "black",
    "bottomlabel.pad": 5.0,
    "bottomlabel.rotation": "horizontal",
    "bottomlabel.sharedpad": 10.0,
    "bottomlabel.size": "med-large",
    "bottomlabel.weight": "bold",
    "cftime.max_display_ticks": 7,
    "cftime.resolution": "DAILY",
    "cftime.time_resolution_format": {
        "SECONDLY": "%S",
        "MINUTELY": "%M",
        "HOURLY": "%H",
        "DAILY": "%d",
        "MONTHLY": "%m",
        "YEARLY": "%Y",
    },
    "cftime.time_unit": "days since 2000-01-01",
    "chord.end": 360.0,
    "chord.endspace": True,
    "chord.order": None,
    "chord.r_lim": (97.0, 100.0),
    "chord.space": 0.0,
    "chord.start": 0.0,
    "chord.ticks_interval": None,
    "cmap.autodiverging": True,
    "cmap.inbounds": True,
    "cmap.levels": 11,
    "cmap.listedthresh": 64,
    "cmap.robust": False,
    "coast.alpha": None,
    "coast.rasterized": False,
    "coast.zorder": 2.0,
    "colorbar.center_levels": False,
    "colorbar.edgecolor": "#000000",
    "colorbar.facecolor": "#FFFFFF",
    "colorbar.fancybox": False,
    "colorbar.insetextend": 0.9,
    "colorbar.insetlength": 8.0,
    "colorbar.insetwidth": 1.2,
    "colorbar.labelrotation": "auto",
    "colorbar.outline": True,
    "colorbar.rasterized": False,
    "colorbar.shadow": False,
    "curved_quiver.arrows_at_end": True,
    "curved_quiver.arrowsize": 1.0,
    "curved_quiver.arrowstyle": "-|>",
    "curved_quiver.density": 10,
    "curved_quiver.grains": 15,
    "curved_quiver.scale": 1.0,
    "edgefix": True,
    "external.shrink": 0.9,
    "font.large": "med-large",
    "font.largesize": "med-large",
    "font.small": "medium",
    "font.smallsize": "medium",
    "formatter.log": False,
    "formatter.min_exponent": 0,
    "formatter.offset_threshold": 4,
    "formatter.use_locale": False,
    "formatter.use_mathtext": False,
    "formatter.use_offset": True,
    "geo.backend": "cartopy",
    "geo.choropleth.country_reso": "110m",
    "geo.choropleth.country_territories": False,
    "geo.choropleth.zorder": None,
    "graph.aspect": "equal",
    "graph.draw_edges": True,
    "graph.draw_grid": False,
    "graph.draw_labels": False,
    "graph.draw_nodes": True,
    "graph.draw_spines": False,
    "graph.facecolor": "none",
    "graph.rescale": True,
    "grid.below": "line",
    "grid.checkoverlap": True,
    "grid.dmslabels": True,
    "grid.geolabels": True,
    "grid.inlinelabels": False,
    "grid.labelcolor": "black",
    "grid.labelpad": 3.0,
    "grid.labelsize": 8.0,
    "grid.labelweight": "normal",
    "grid.nsteps": 250,
    "grid.pad": 3.0,
    "grid.rotatelabels": False,
    "grid.style": "-",
    "grid.width": 0.6,
    "grid.widthratio": 0.5,
    "gridminor.style": "-",
    "gridminor.width": 0.3,
    "inlineformat": None,
    "innerborders": False,
    "innerborders.alpha": None,
    "innerborders.color": "black",
    "innerborders.linewidth": 0.6,
    "innerborders.zorder": 2.0,
    "kde.points": 200,
    "lakes.alpha": None,
    "lakes.rasterized": False,
    "lakes.zorder": 1.0,
    "land.alpha": None,
    "land.rasterized": False,
    "land.zorder": 1.0,
    "leftlabel.color": "black",
    "leftlabel.pad": 5.0,
    "leftlabel.rotation": "vertical",
    "leftlabel.sharedpad": 10.0,
    "leftlabel.size": "med-large",
    "leftlabel.weight": "bold",
    "legend.cat.alpha": None,
    "legend.cat.line": False,
    "legend.cat.linestyle": "-",
    "legend.cat.linewidth": 2.0,
    "legend.cat.marker": "o",
    "legend.cat.markeredgecolor": None,
    "legend.cat.markeredgewidth": None,
    "legend.cat.markersize": 6.0,
    "legend.geo.alpha": None,
    "legend.geo.country_proj": None,
    "legend.geo.country_reso": "110m",
    "legend.geo.country_territories": False,
    "legend.geo.edgecolor": "0.25",
    "legend.geo.facecolor": None,
    "legend.geo.fill": None,
    "legend.geo.handlesize": 1.0,
    "legend.geo.linewidth": 1.0,
    "legend.num.alpha": None,
    "legend.num.cmap": "viridis",
    "legend.num.edgecolor": None,
    "legend.num.format": None,
    "legend.num.linewidth": 0.0,
    "legend.num.n": 5,
    "legend.size.alpha": None,
    "legend.size.area": True,
    "legend.size.color": "0.35",
    "legend.size.format": None,
    "legend.size.marker": "o",
    "legend.size.markeredgecolor": None,
    "legend.size.markeredgewidth": None,
    "legend.size.minsize": 3.0,
    "legend.size.scale": 1.0,
    "lollipop.markersize": 36.0,
    "lollipop.stemcolor": "black",
    "lollipop.stemlinestyle": "-",
    "lollipop.stemwidth": 0.6,
    "margin": 0.05,
    "mathtext.cm_symbols": False,
    "meta.color": "#22252A",
    "meta.edgecolor": "#22252A",
    "meta.linewidth": 0.7,
    "meta.width": 0.7,
    "navigation.preview": True,
    "negcolor": "blue7",
    "ocean.alpha": None,
    "ocean.rasterized": False,
    "ocean.zorder": 1.0,
    "phylogeny.align_leaf_label": True,
    "phylogeny.end": 360.0,
    "phylogeny.format": "newick",
    "phylogeny.ignore_branch_length": False,
    "phylogeny.ladderize": False,
    "phylogeny.leaf_label_rmargin": 2.0,
    "phylogeny.leaf_label_size": None,
    "phylogeny.outer": True,
    "phylogeny.r_lim": (50.0, 100.0),
    "phylogeny.reverse": False,
    "phylogeny.start": 0.0,
    "poscolor": "red7",
    "radar.bg_color": "#eeeeee80",
    "radar.circular": False,
    "radar.fill": True,
    "radar.grid_interval_ratio": 0.2,
    "radar.marker_size": 0,
    "radar.r_lim": (0.0, 100.0),
    "radar.show_grid_label": True,
    "radar.vmax": 100.0,
    "radar.vmin": 0.0,
    "raincloud.box": True,
    "raincloud.box.fill": True,
    "raincloud.box.showfliers": False,
    "raincloud.box.width": 0.12,
    "raincloud.box.zorder": 3.0,
    "raincloud.cloud": True,
    "raincloud.cloud.alpha": 0.4,
    "raincloud.cloud.width": 0.6,
    "raincloud.jitter": 0.08,
    "raincloud.offset": 0.15,
    "raincloud.orientation": "vertical",
    "raincloud.rain": True,
    "raincloud.rain.alpha": 0.5,
    "raincloud.rain.linewidth": 0.0,
    "raincloud.rain.markersize": 12.0,
    "raincloud.seed": 0,
    "raincloud.side": "high",
    "reso": "lo",
    "ribbon.flow.alpha": 0.58,
    "ribbon.flow.curvature": 0.45,
    "ribbon.nodewidth": 0.018,
    "ribbon.rowheightratio": 2.2,
    "ribbon.topic_label_box": True,
    "ribbon.topic_label_offset": 0.028,
    "ribbon.topic_label_size": 7.4,
    "ribbon.topic_labels": True,
    "ribbon.xmargin": 0.12,
    "ribbon.ymargin": 0.08,
    "rightlabel.color": "black",
    "rightlabel.pad": 5.0,
    "rightlabel.rotation": "vertical",
    "rightlabel.sharedpad": 10.0,
    "rightlabel.size": "med-large",
    "rightlabel.weight": "bold",
    "rivers.alpha": None,
    "rivers.rasterized": False,
    "rivers.zorder": 2.0,
    "sankey.align": "center",
    "sankey.connect": (0, 0),
    "sankey.flow.alpha": 0.75,
    "sankey.flow.curvature": 0.5,
    "sankey.flow_label_pos": 0.5,
    "sankey.flow_labels": False,
    "sankey.flow_sort": True,
    "sankey.margin": 0.05,
    "sankey.node.facecolor": "0.75",
    "sankey.node_label_offset": 0.01,
    "sankey.node_label_outside": "auto",
    "sankey.node_labels": True,
    "sankey.nodepad": 0.02,
    "sankey.nodewidth": 0.03,
    "sankey.other_label": "Other",
    "sankey.pathlabel": "",
    "sankey.pathlengths": 0.25,
    "sankey.rotation": 0.0,
    "sankey.trunklength": 1.0,
    "style": None,
    "subplots.align": False,
    "subplots.equalspace": False,
    "subplots.groupspace": True,
    "subplots.pixelsnap": False,
    "text.align": False,
    "text.align.arrows": False,
    "text.align.maxiter": 60,
    "text.align.pad": 2.0,
    "text.borderstyle": "bevel",
    "text.curved.avoid_overlap": True,
    "text.curved.curvature_pad": 2.0,
    "text.curved.ellipsis": False,
    "text.curved.min_advance": 1.0,
    "text.curved.overlap_tol": 0.1,
    "text.curved.upright": True,
    "tick.labelpad": 2.0,
    "tick.labelweight": "normal",
    "tick.width": 0.6,
    "tick.widthratio": 0.8,
    "title.above": True,
    "title.bboxalpha": 0.5,
    "title.bboxcolor": "white",
    "title.bboxpad": None,
    "title.bboxstyle": "square",
    "toplabel.color": "black",
    "toplabel.pad": 5.0,
    "toplabel.rotation": "horizontal",
    "toplabel.sharedpad": 10.0,
    "toplabel.size": "med-large",
    "toplabel.weight": "bold",
    "treemap.group.alpha": 0.12,
    "treemap.group.edgecolor": "white",
    "treemap.group.linewidth": 1.2,
    "treemap.group.text.color": "auto",
    "treemap.group.text.size": 10.0,
    "treemap.group.text.weight": "bold",
    "treemap.group_labels": True,
    "treemap.group_pad": 0.018,
    "treemap.pad": 0.008,
    "treemap.patch.edgecolor": "white",
    "treemap.patch.linewidth": 0.6,
    "treemap.rect": (0.0, 0.0, 1.0, 1.0),
    "treemap.show_values": False,
    "treemap.text.color": "auto",
    "treemap.text.size": 9.0,
    "treemap.value_format": "{:g}",
    "ultraplot.check_for_latest_version": False,
    "ultraplot.eager_import": False,
    "unitformat": "L",
    # Extended Matplotlib parameters
    "agg.path.chunksize": 0,
    "animation.bitrate": -1,
    "animation.codec": "h264",
    "animation.convert_args": ["-layers", "OptimizePlus"],
    "animation.convert_path": "convert",
    "animation.embed_limit": 20.0,
    "animation.ffmpeg_args": [],
    "animation.ffmpeg_path": "ffmpeg",
    "animation.frame_format": "png",
    "animation.html": "none",
    "animation.writer": "ffmpeg",
    "axes.formatter.min_exponent": 0,
    "axes.formatter.offset_threshold": 4,
    "axes.formatter.use_locale": False,
    "axes.formatter.useoffset": True,
    "axes.grid.axis": "both",
    "axes.titlelocation": "center",
    "axes.titley": None,
    "axes.unicode_minus": True,
    "axes.zmargin": 0.05,
    "axes3d.automargin": False,
    "axes3d.depthshade": True,
    "axes3d.depthshade_minalpha": 0.3,
    "axes3d.grid": True,
    "axes3d.mouserotationstyle": "arcball",
    "axes3d.snap_rotation": 5.0,
    "axes3d.trackballborder": 0.2,
    "axes3d.trackballsize": 0.667,
    "axes3d.xaxis.panecolor": (0.95, 0.95, 0.95, 0.5),
    "axes3d.yaxis.panecolor": (0.9, 0.9, 0.9, 0.5),
    "axes3d.zaxis.panecolor": (0.925, 0.925, 0.925, 0.5),
    "backend": "wgpu",
    "rosti_messages": True,
    "backend_fallback": True,
    "boxplot.bootstrap": None,
    "boxplot.boxprops.color": "black",
    "boxplot.boxprops.linestyle": "-",
    "boxplot.boxprops.linewidth": 1.0,
    "boxplot.capprops.color": "black",
    "boxplot.capprops.linestyle": "-",
    "boxplot.capprops.linewidth": 1.0,
    "boxplot.flierprops.color": "black",
    "boxplot.flierprops.linestyle": "none",
    "boxplot.flierprops.linewidth": 1.0,
    "boxplot.flierprops.marker": "o",
    "boxplot.flierprops.markeredgecolor": "black",
    "boxplot.flierprops.markeredgewidth": 1.0,
    "boxplot.flierprops.markerfacecolor": "none",
    "boxplot.flierprops.markersize": 6.0,
    "boxplot.meanline": False,
    "boxplot.meanprops.color": "C2",
    "boxplot.meanprops.linestyle": "--",
    "boxplot.meanprops.linewidth": 1.0,
    "boxplot.meanprops.marker": "^",
    "boxplot.meanprops.markeredgecolor": "C2",
    "boxplot.meanprops.markerfacecolor": "C2",
    "boxplot.meanprops.markersize": 6.0,
    "boxplot.medianprops.color": "C1",
    "boxplot.medianprops.linestyle": "-",
    "boxplot.medianprops.linewidth": 1.0,
    "boxplot.notch": False,
    "boxplot.patchartist": False,
    "boxplot.showbox": True,
    "boxplot.showcaps": True,
    "boxplot.showfliers": True,
    "boxplot.showmeans": False,
    "boxplot.vertical": True,
    "boxplot.whiskerprops.color": "black",
    "boxplot.whiskerprops.linestyle": "-",
    "boxplot.whiskerprops.linewidth": 1.0,
    "boxplot.whiskers": 1.5,
    "contour.algorithm": "mpl2014",
    "contour.corner_mask": True,
    "contour.linewidth": None,
    "contour.negative_linestyle": "dashed",
    "date.autoformatter.day": "%Y-%m-%d",
    "date.autoformatter.hour": "%m-%d %H",
    "date.autoformatter.microsecond": "%M:%S.%f",
    "date.autoformatter.minute": "%d %H:%M",
    "date.autoformatter.month": "%Y-%m",
    "date.autoformatter.second": "%H:%M:%S",
    "date.autoformatter.year": "%Y",
    "date.converter": "auto",
    "date.epoch": "1970-01-01T00:00:00",
    "date.interval_multiples": True,
    "docstring.hardcopy": False,
    "errorbar.capsize": 0.0,
    "errorbar.capthick": None,
    "errorbar.elinewidth": None,
    "figure.constrained_layout.h_pad": 0.04167,
    "figure.constrained_layout.hspace": 0.02,
    "figure.constrained_layout.use": False,
    "figure.constrained_layout.w_pad": 0.04167,
    "figure.constrained_layout.wspace": 0.02,
    "figure.figsize": [4.0, 4.0],
    "figure.frameon": True,
    "figure.hooks": [],
    "figure.labelsize": "large",
    "figure.labelweight": "normal",
    "figure.max_open_warning": 20,
    "figure.raise_window": True,
    "figure.subplot.bottom": 0.11,
    "figure.subplot.hspace": 0.2,
    "figure.subplot.left": 0.125,
    "figure.subplot.right": 0.9,
    "figure.subplot.top": 0.88,
    "figure.subplot.wspace": 0.2,
    "font.cursive": [
        "TeX Gyre Chorus",
        "Apple Chancery",
        "Felipa",
        "Sand",
        "Script MT",
        "Textile",
        "Zapf Chancery",
        "cursive",
    ],
    "font.enable_last_resort": True,
    "font.fantasy": [
        "TeX Gyre Adventor",
        "Avant Garde",
        "Charcoal",
        "Chicago",
        "Comic Sans MS",
        "Futura",
        "Humor Sans",
        "Impact",
        "Optima",
        "Western",
        "xkcd",
        "fantasy",
    ],
    "font.stretch": "normal",
    "font.style": "normal",
    "font.variant": "normal",
    "grid.major.alpha": None,
    "grid.major.color": None,
    "grid.major.linestyle": None,
    "grid.major.linewidth": None,
    "hist.bins": 10,
    "image.aspect": "equal",
    "image.cmap": "Fire",
    "image.composite_image": True,
    "image.interpolation": "none",
    "image.interpolation_stage": "auto",
    "image.lut": 256,
    "image.origin": "upper",
    "image.resample": True,
    "interactive": False,
    "keymap.back": ["left", "c", "backspace", "MouseButton.BACK"],
    "keymap.copy": ["ctrl+c", "cmd+c"],
    "keymap.forward": ["right", "v", "MouseButton.FORWARD"],
    "keymap.fullscreen": ["f", "ctrl+f"],
    "keymap.grid": ["g"],
    "keymap.grid_minor": ["G"],
    "keymap.help": ["f1"],
    "keymap.home": ["h", "r", "home"],
    "keymap.pan": ["p"],
    "keymap.quit": ["ctrl+w", "cmd+w", "q"],
    "keymap.quit_all": [],
    "keymap.save": ["s", "ctrl+s"],
    "keymap.xscale": ["k", "L"],
    "keymap.yscale": ["l"],
    "keymap.zoom": ["o"],
    "legend.borderaxespad": 0.0,
    "legend.columnspacing": 1.5,
    "legend.fancybox": False,
    "legend.handleheight": 1.0,
    "legend.handletextpad": 0.5,
    "legend.labelcolor": "None",
    "legend.labelspacing": 0.5,
    "legend.linewidth": None,
    "legend.markerscale": 1.0,
    "legend.numpoints": 1,
    "legend.scatterpoints": 1,
    "legend.shadow": False,
    "lines.antialiased": True,
    "lines.color": "C0",
    "lines.dash_capstyle": "butt",
    "lines.dash_joinstyle": "round",
    "lines.dashdot_pattern": [6.4, 1.6, 1.0, 1.6],
    "lines.dashed_pattern": [3.7, 1.6],
    "lines.dotted_pattern": [1.0, 1.65],
    "lines.markeredgecolor": "auto",
    "lines.markerfacecolor": "auto",
    "lines.scale_dashes": True,
    "lines.solid_joinstyle": "round",
    "macosx.window_mode": "system",
    "markers.fillstyle": "full",
    "mathtext.bf": "regular:bold",
    "mathtext.bfit": "sans:italic:bold",
    "mathtext.cal": "cursive",
    "mathtext.default": "it",
    "mathtext.fallback": "stixsans",
    "mathtext.fontset": "dejavusans",
    "mathtext.it": "regular:italic",
    "mathtext.rm": "regular",
    "mathtext.sf": "regular",
    "mathtext.tt": "monospace",
    "patch.antialiased": True,
    "patch.force_edgecolor": False,
    "path.effects": [],
    "path.simplify": True,
    "path.simplify_threshold": 0.111111111111,
    "path.sketch": None,
    "path.snap": True,
    "pcolor.shading": "auto",
    "pcolormesh.snap": True,
    "pdf.compression": 6,
    "pdf.fonttype": 3,
    "pdf.inheritcolor": False,
    "pdf.use14corefonts": False,
    "pgf.preamble": "",
    "pgf.rcfonts": True,
    "pgf.texsystem": "xelatex",
    "polaraxes.grid": True,
    "ps.distiller.res": 6000,
    "ps.fonttype": 3,
    "ps.papersize": "letter",
    "ps.useafm": False,
    "ps.usedistiller": None,
    "savefig.bbox": None,
    "savefig.directory": "",
    "savefig.dpi": 300.0,
    "savefig.edgecolor": "auto",
    "savefig.facecolor": "white",
    "savefig.format": "pdf",
    "savefig.orientation": "portrait",
    "savefig.pad_inches": 0.1,
    "savefig.transparent": False,
    "scatter.edgecolors": "face",
    "scatter.marker": "o",
    "svg.fonttype": "path",
    "svg.hashsalt": None,
    "svg.id": None,
    "svg.image_inline": True,
    "text.antialiased": True,
    "text.color": "black",
    "text.hinting": "default",
    "text.hinting_factor": None,
    "text.kerning_factor": None,
    "text.language": None,
    "text.latex.engine": "latex",
    "text.latex.preamble": "",
    "text.mode": "mathtext",
    "text.parse_math": True,
    "text.typst.preamble": "",
    "text.usetex": False,
    "text.usetypst": False,
    "timezone": "UTC",
    "tk.window_focus": False,
    "toolbar": "toolbar2",
    "webagg.address": "127.0.0.1",
    "webagg.open_in_browser": True,
    "webagg.port": 8988,
    "webagg.port_retries": 50,
    "xaxis.labellocation": "center",
    "xtick.alignment": "center",
    "xtick.labelbottom": True,
    "xtick.labelcolor": "#000000",
    "xtick.labeltop": False,
    "xtick.major.bottom": True,
    "xtick.major.top": True,
    "xtick.minor.bottom": True,
    "xtick.minor.ndivs": "auto",
    "xtick.minor.pad": 2.0,
    "xtick.minor.top": True,
    "yaxis.labellocation": "center",
    "ytick.alignment": "center_baseline",
    "ytick.labelcolor": "#000000",
    "ytick.labelleft": True,
    "ytick.labelright": False,
    "ytick.major.left": True,
    "ytick.major.right": True,
    "ytick.minor.left": True,
    "ytick.minor.ndivs": "auto",
    "ytick.minor.pad": 2.0,
    "ytick.minor.right": True,
}

_ULTRAPLOT_RC_KEYS: tuple[str, ...] = (
    "abc",
    "abc.bbox",
    "abc.bboxalpha",
    "abc.bboxcolor",
    "abc.bboxpad",
    "abc.bboxstyle",
    "abc.border",
    "abc.borderwidth",
    "abc.color",
    "abc.loc",
    "abc.size",
    "abc.titlepad",
    "abc.weight",
    "autoformat",
    "axes.alpha",
    "axes.inbounds",
    "axes.margin",
    "axes.sticky_edges",
    "bar.bar_labels",
    "borders",
    "borders.alpha",
    "borders.color",
    "borders.linewidth",
    "borders.rasterized",
    "borders.zorder",
    "bottomlabel.color",
    "bottomlabel.pad",
    "bottomlabel.rotation",
    "bottomlabel.sharedpad",
    "bottomlabel.size",
    "bottomlabel.weight",
    "cftime.max_display_ticks",
    "cftime.resolution",
    "cftime.time_resolution_format",
    "cftime.time_unit",
    "chord.end",
    "chord.endspace",
    "chord.order",
    "chord.r_lim",
    "chord.space",
    "chord.start",
    "chord.ticks_interval",
    "cmap",
    "cmap.autodiverging",
    "cmap.cyclic",
    "cmap.discrete",
    "cmap.diverging",
    "cmap.inbounds",
    "cmap.levels",
    "cmap.listedthresh",
    "cmap.lut",
    "cmap.qualitative",
    "cmap.robust",
    "cmap.sequential",
    "coast",
    "coast.alpha",
    "coast.color",
    "coast.linewidth",
    "coast.rasterized",
    "coast.zorder",
    "colorbar.center_levels",
    "colorbar.edgecolor",
    "colorbar.extend",
    "colorbar.facecolor",
    "colorbar.fancybox",
    "colorbar.framealpha",
    "colorbar.frameon",
    "colorbar.grid",
    "colorbar.insetextend",
    "colorbar.insetlength",
    "colorbar.insetpad",
    "colorbar.insetwidth",
    "colorbar.labelrotation",
    "colorbar.length",
    "colorbar.loc",
    "colorbar.outline",
    "colorbar.pad",
    "colorbar.rasterized",
    "colorbar.shadow",
    "colorbar.width",
    "curved_quiver.arrows_at_end",
    "curved_quiver.arrowsize",
    "curved_quiver.arrowstyle",
    "curved_quiver.density",
    "curved_quiver.grains",
    "curved_quiver.scale",
    "cycle",
    "edgefix",
    "external.shrink",
    "figure.margin",
    "font.large",
    "font.largesize",
    "font.name",
    "font.small",
    "font.smallsize",
    "formatter.limits",
    "formatter.log",
    "formatter.min_exponent",
    "formatter.offset_threshold",
    "formatter.precision",
    "formatter.timerotation",
    "formatter.use_locale",
    "formatter.use_mathtext",
    "formatter.use_offset",
    "formatter.zerotrim",
    "geo.backend",
    "geo.choropleth.country_reso",
    "geo.choropleth.country_territories",
    "geo.choropleth.zorder",
    "geo.extent",
    "geo.lat0",
    "geo.lon0",
    "geo.round",
    "graph.aspect",
    "graph.draw_edges",
    "graph.draw_grid",
    "graph.draw_labels",
    "graph.draw_nodes",
    "graph.draw_spines",
    "graph.facecolor",
    "graph.rescale",
    "grid",
    "grid.below",
    "grid.checkoverlap",
    "grid.dms",
    "grid.dmslabels",
    "grid.geolabels",
    "grid.inlinelabels",
    "grid.labelcolor",
    "grid.labelpad",
    "grid.labels",
    "grid.labelsize",
    "grid.labelweight",
    "grid.latstep",
    "grid.linestyle",
    "grid.linewidth",
    "grid.lonstep",
    "grid.nsteps",
    "grid.pad",
    "grid.rotatelabels",
    "grid.style",
    "grid.width",
    "grid.widthratio",
    "gridminor",
    "gridminor.alpha",
    "gridminor.color",
    "gridminor.linestyle",
    "gridminor.linewidth",
    "gridminor.style",
    "gridminor.width",
    "inlineformat",
    "innerborders",
    "innerborders.alpha",
    "innerborders.color",
    "innerborders.linewidth",
    "innerborders.zorder",
    "kde.points",
    "label.color",
    "label.pad",
    "label.size",
    "label.weight",
    "lakes",
    "lakes.alpha",
    "lakes.color",
    "lakes.rasterized",
    "lakes.zorder",
    "land",
    "land.alpha",
    "land.color",
    "land.rasterized",
    "land.zorder",
    "leftlabel.color",
    "leftlabel.pad",
    "leftlabel.rotation",
    "leftlabel.sharedpad",
    "leftlabel.size",
    "leftlabel.weight",
    "legend.cat.alpha",
    "legend.cat.line",
    "legend.cat.linestyle",
    "legend.cat.linewidth",
    "legend.cat.marker",
    "legend.cat.markeredgecolor",
    "legend.cat.markeredgewidth",
    "legend.cat.markersize",
    "legend.geo.alpha",
    "legend.geo.country_proj",
    "legend.geo.country_reso",
    "legend.geo.country_territories",
    "legend.geo.edgecolor",
    "legend.geo.facecolor",
    "legend.geo.fill",
    "legend.geo.handlesize",
    "legend.geo.linewidth",
    "legend.num.alpha",
    "legend.num.cmap",
    "legend.num.edgecolor",
    "legend.num.format",
    "legend.num.linewidth",
    "legend.num.n",
    "legend.size.alpha",
    "legend.size.area",
    "legend.size.color",
    "legend.size.format",
    "legend.size.marker",
    "legend.size.markeredgecolor",
    "legend.size.markeredgewidth",
    "legend.size.minsize",
    "legend.size.scale",
    "locator.nbins",
    "lollipop.markersize",
    "lollipop.stemcolor",
    "lollipop.stemlinestyle",
    "lollipop.stemwidth",
    "margin",
    "mathtext.cm_symbols",
    "meta.color",
    "meta.edgecolor",
    "meta.linewidth",
    "meta.width",
    "navigation.preview",
    "negcolor",
    "ocean",
    "ocean.alpha",
    "ocean.color",
    "ocean.rasterized",
    "ocean.zorder",
    "phylogeny.align_leaf_label",
    "phylogeny.end",
    "phylogeny.format",
    "phylogeny.ignore_branch_length",
    "phylogeny.ladderize",
    "phylogeny.leaf_label_rmargin",
    "phylogeny.leaf_label_size",
    "phylogeny.outer",
    "phylogeny.r_lim",
    "phylogeny.reverse",
    "phylogeny.start",
    "poscolor",
    "radar.bg_color",
    "radar.circular",
    "radar.fill",
    "radar.grid_interval_ratio",
    "radar.marker_size",
    "radar.r_lim",
    "radar.show_grid_label",
    "radar.vmax",
    "radar.vmin",
    "raincloud.box",
    "raincloud.box.fill",
    "raincloud.box.showfliers",
    "raincloud.box.width",
    "raincloud.box.zorder",
    "raincloud.cloud",
    "raincloud.cloud.alpha",
    "raincloud.cloud.width",
    "raincloud.jitter",
    "raincloud.offset",
    "raincloud.orientation",
    "raincloud.rain",
    "raincloud.rain.alpha",
    "raincloud.rain.linewidth",
    "raincloud.rain.markersize",
    "raincloud.seed",
    "raincloud.side",
    "reso",
    "ribbon.flow.alpha",
    "ribbon.flow.curvature",
    "ribbon.nodewidth",
    "ribbon.rowheightratio",
    "ribbon.topic_label_box",
    "ribbon.topic_label_offset",
    "ribbon.topic_label_size",
    "ribbon.topic_labels",
    "ribbon.xmargin",
    "ribbon.ymargin",
    "rightlabel.color",
    "rightlabel.pad",
    "rightlabel.rotation",
    "rightlabel.sharedpad",
    "rightlabel.size",
    "rightlabel.weight",
    "rivers",
    "rivers.alpha",
    "rivers.color",
    "rivers.linewidth",
    "rivers.rasterized",
    "rivers.zorder",
    "sankey.align",
    "sankey.connect",
    "sankey.flow.alpha",
    "sankey.flow.curvature",
    "sankey.flow_label_pos",
    "sankey.flow_labels",
    "sankey.flow_sort",
    "sankey.margin",
    "sankey.node.facecolor",
    "sankey.node_label_offset",
    "sankey.node_label_outside",
    "sankey.node_labels",
    "sankey.nodepad",
    "sankey.nodewidth",
    "sankey.other_label",
    "sankey.pathlabel",
    "sankey.pathlengths",
    "sankey.rotation",
    "sankey.trunklength",
    "style",
    "subplots.align",
    "subplots.equalspace",
    "subplots.groupspace",
    "subplots.hspace",
    "subplots.innerpad",
    "subplots.outerpad",
    "subplots.panelpad",
    "subplots.panelwidth",
    "subplots.pixelsnap",
    "subplots.refwidth",
    "subplots.share",
    "subplots.span",
    "subplots.tight",
    "subplots.wspace",
    "suptitle.color",
    "suptitle.pad",
    "suptitle.size",
    "suptitle.weight",
    "text.align",
    "text.align.arrows",
    "text.align.maxiter",
    "text.align.pad",
    "text.borderstyle",
    "text.curved.avoid_overlap",
    "text.curved.curvature_pad",
    "text.curved.ellipsis",
    "text.curved.min_advance",
    "text.curved.overlap_tol",
    "text.curved.upright",
    "text.mode",
    "text.typst.preamble",
    "text.usetypst",
    "theme",
    "tick.color",
    "tick.dir",
    "tick.labelcolor",
    "tick.labelpad",
    "tick.labelsize",
    "tick.labelweight",
    "tick.len",
    "tick.lenratio",
    "tick.linewidth",
    "tick.minor",
    "tick.pad",
    "tick.width",
    "tick.widthratio",
    "title.above",
    "title.bbox",
    "title.bboxalpha",
    "title.bboxcolor",
    "title.bboxpad",
    "title.bboxstyle",
    "title.border",
    "title.borderwidth",
    "title.color",
    "title.loc",
    "title.pad",
    "title.size",
    "title.weight",
    "toplabel.color",
    "toplabel.pad",
    "toplabel.rotation",
    "toplabel.sharedpad",
    "toplabel.size",
    "toplabel.weight",
    "treemap.group.alpha",
    "treemap.group.edgecolor",
    "treemap.group.linewidth",
    "treemap.group.text.color",
    "treemap.group.text.size",
    "treemap.group.text.weight",
    "treemap.group_labels",
    "treemap.group_pad",
    "treemap.pad",
    "treemap.patch.edgecolor",
    "treemap.patch.linewidth",
    "treemap.rect",
    "treemap.show_values",
    "treemap.text.color",
    "treemap.text.size",
    "treemap.value_format",
    "ultraplot.check_for_latest_version",
    "ultraplot.eager_import",
    "unitformat",
)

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


def _canonical_key(key: str) -> str:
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


def _parse_rc_scalar(raw: str) -> Any:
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
    except Exception:
        pass
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_rc_scalar(part) for part in inner.split(",")]
    return text


def _format_rc_value(val: Any) -> str:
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


class _RcContext:
    """Context manager returned by `rc.context(...)` that restores prior `rc` state on exit."""

    def __init__(self, configurator: RcConfigurator, updates: dict[str, Any]) -> None:
        self._rc = configurator
        self._updates = updates
        self._saved_values: dict[str, Any] = {}
        self._saved_explicit: set[str] = set()
        self._ctx_dict: dict[str, Any] = {}

    def _restore(self) -> None:
        if self._rc._context_stack and self._rc._context_stack[-1] is self._ctx_dict:
            self._rc._context_stack.pop()
        dict.clear(self._rc)
        dict.update(self._rc, self._saved_values)
        self._rc._explicit = self._saved_explicit
        object.__setattr__(self._rc, "_theme_override_cache", None)

    def __enter__(self) -> RcConfigurator:
        self._saved_values = dict.copy(self._rc)
        self._saved_explicit = set(self._rc._explicit)
        self._ctx_dict = {}
        self._rc._context_stack.append(self._ctx_dict)
        try:
            for key, value in self._updates.items():
                self._rc[key] = value
                self._ctx_dict[_canonical_key(key)] = value
        except BaseException:
            self._restore()
            raise
        return self._rc

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._restore()


class _StyleContext(str):
    """Theme-name string returned by ``use_style()`` that also acts as a context manager.

    Calling ``plt.use_style(style)`` applies the requested style immediately and
    returns a ``str`` subclass equal to the active theme name. When entered with
    ``with plt.use_style(style):``, exiting the block restores the exact prior
    ``rc`` values, explicit-override keys, and theme cache.
    """

    _rc: RcConfigurator
    _saved_values: dict[str, Any]
    _saved_explicit: set[str]
    _restored: bool

    def __new__(
        cls,
        theme_name: str,
        configurator: RcConfigurator,
        saved_values: dict[str, Any],
        saved_explicit: set[str],
    ) -> _StyleContext:
        obj = super().__new__(cls, theme_name)
        obj._rc = configurator
        obj._saved_values = saved_values
        obj._saved_explicit = saved_explicit
        obj._restored = False
        return obj

    def _restore(self) -> None:
        if self._restored:
            return
        self._restored = True
        dict.clear(self._rc)
        dict.update(self._rc, self._saved_values)
        self._rc._explicit = set(self._saved_explicit)
        object.__setattr__(self._rc, "_theme_override_cache", None)

    def __enter__(self) -> _StyleContext:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._restore()


class _RcSubView(MutableMapping[str, Any]):
    """Live synchronized dict-like sub-view (`rc_ultraplot` / `rc_matplotlib`) over `RcConfigurator`."""

    def __init__(
        self,
        configurator: RcConfigurator,
        name: str,
        keys: tuple[str, ...],
        *,
        extra_aliases: Mapping[str, str] | None = None,
    ) -> None:
        self._rc = configurator
        self._name = name
        self._keys = keys
        self._key_set = frozenset(keys)
        self._lower_map: dict[str, str] = {k.lower(): k for k in keys}
        if extra_aliases:
            for alias, target in extra_aliases.items():
                if target in self._key_set:
                    self._lower_map[alias.lower()] = target

    def _resolve_key(self, key: object) -> str:
        if not isinstance(key, str):
            raise KeyError(f"Invalid rc key {key!r}; expected str")
        if key in self._key_set:
            return key
        low = key.strip().lower()
        resolved = self._lower_map.get(low)
        if resolved is None:
            raise KeyError(f"Unknown {self._name} key: {key!r}")
        return resolved

    def __len__(self) -> int:
        return len(self._keys)

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return key in self._key_set or key.strip().lower() in self._lower_map

    def __getitem__(self, key: str) -> Any:
        resolved = self._resolve_key(key)
        return self._rc[resolved]

    def __setitem__(self, key: str, value: Any) -> None:
        resolved = self._resolve_key(key)
        self._rc[resolved] = value

    def __delitem__(self, key: str) -> None:
        self._resolve_key(key)
        raise RuntimeError(f"{self._name} keys cannot be deleted; use rc.reset()")

    def find(self, key: str, context: bool = False) -> Any:
        """Return the setting for `key` if it belongs to this view, else `None`."""
        if key not in self:
            return None
        return self._rc.find(self._resolve_key(key), context=context)

    def fill(self, props: Mapping[str, Any], context: bool = False) -> dict[str, Any]:
        """Resolve `{target_kwarg: rc_key}` mappings for keys in this view."""
        if not isinstance(props, Mapping):
            raise TypeError(f"fill expects a mapping, got {type(props).__name__}")
        out: dict[str, Any] = {}
        for target_key, rc_key in props.items():
            if isinstance(rc_key, str) and rc_key in self:
                val = self._rc.find(self._resolve_key(rc_key), context=context)
                if val is not None:
                    out[str(target_key)] = val
        return out

    def category(
        self, prefix: str, *, trimcat: bool = True, context: bool = False
    ) -> dict[str, Any]:
        """Return view settings beginning with `prefix + '.'`."""
        cat = str(prefix).strip().rstrip(".")
        head = f"{cat}."
        out: dict[str, Any] = {}
        for k in self._keys:
            if not k.startswith(head):
                continue
            val = self._rc.find(k, context=context)
            if val is None:
                continue
            out[k[len(head) :] if trimcat else k] = val
        return out

    def context(self, *args: Any, **kwargs: Any) -> _RcContext:
        """Delegate to `rc.context(...)`."""
        return self._rc.context(*args, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain `dict` snapshot of this view."""
        return {k: self._rc[k] for k in self._keys}

    def copy(self) -> dict[str, Any]:
        """Return a shallow `dict` copy of this view."""
        return self.to_dict()

    def __repr__(self) -> str:
        return f"{self._name}({self.to_dict()!r})"


class RcConfigurator(dict[str, Any]):
    r"""Dict-like global configuration store with dot access, ``context(...)``, ``fill(...)``, and ``reset()``.

    Supports both UltraPlot short keys (such as ``"cycle"``, ``"font.size"``,
    ``"grid"``, ``"subplots.refwidth"``) and Matplotlib rcParams aliases
    (such as ``"axes.prop_cycle"``, ``"axes.grid"``, ``"lines.linewidth"``).

    Parameters
    ----------
    defaults : Mapping[str, Any], optional
        Initial key-value mapping populating the configurator. Defaults to
        Plotato's built-in UltraPlot-compatible defaults when ``None``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 4.0 * np.pi, 160)
    >>> with plt.rc.context({"font.size": 10.0, "grid": True, "cycle": "wada_kyoto"}):
    ...     fig, ax = plt.subplots(refwidth=3.6)
    ...     ax.plot(x, np.sin(x), label="sin")
    ...     ax.plot(x, np.cos(x), label="cos")
    ...     ax.format(xlabel=r"Phase ($\phi$, rad)", ylabel="Amplitude ($A$)")
    ...     svg = fig.to_svg()
    """

    def __init__(self, defaults: Mapping[str, Any] | None = None) -> None:
        initial = dict(_DEFAULT_RC) if defaults is None else dict(defaults)
        super().__init__(initial)
        object.__setattr__(self, "_explicit", set())
        object.__setattr__(self, "_context_stack", [])
        object.__setattr__(self, "_theme_override_cache", None)

    @property
    def defaults(self) -> dict[str, Any]:
        """Return a shallow copy of the built-in UltraPlot default `rc` values."""
        return dict(_DEFAULT_RC)

    @property
    def rc_ultraplot(self) -> _RcSubView:
        """Synchronized UltraPlot-domain view wrapping this configurator."""
        return rc_ultraplot

    @property
    def rc_matplotlib(self) -> _RcSubView:
        """Synchronized Matplotlib-domain view wrapping this configurator."""
        return rc_matplotlib

    @property
    def changed(self) -> dict[str, Any]:
        """Return a dict of settings whose values currently differ from built-in defaults."""
        diff: dict[str, Any] = {}
        for k, v in self.items():
            if k not in _DEFAULT_RC or v != _DEFAULT_RC[k]:
                diff[k] = v
        return diff

    def is_explicit(self, key: str) -> bool:
        """Return ``True`` if ``key`` was explicitly modified by the user or an active ``rc.context``.

        Parameters
        ----------
        key : str
            Configuration key name (UltraPlot or Matplotlib alias).

        Returns
        -------
        bool
            ``True`` if ``key`` has been explicitly assigned since initialization
            or the last ``reset()``, else ``False``.
        """
        return _canonical_key(key) in self._explicit

    def __getitem__(self, key: str) -> Any:
        return super().__getitem__(_canonical_key(key))

    def __setitem__(self, key: str, value: Any) -> None:
        canon = _canonical_key(key)
        if canon == "text.mode":
            if not isinstance(value, str):
                raise ValueError(
                    f"Invalid text.mode {value!r}; expected 'mathtext', 'typst', or 'plain'"
                )
            norm_mode = value.strip().lower()
            if norm_mode not in ("mathtext", "typst", "plain"):
                raise ValueError(
                    f"Invalid text.mode {value!r}; expected 'mathtext', 'typst', or 'plain'"
                )
            value = norm_mode
        elif canon == "text.usetypst":
            if not isinstance(value, bool):
                raise ValueError(
                    f"Invalid text.usetypst {value!r}; expected a bool (True or False)"
                )
        elif canon == "text.typst.preamble":
            if value is None:
                value = ""
            elif not isinstance(value, str):
                raise ValueError(
                    f"Invalid text.typst.preamble {value!r}; expected a str"
                )
        if canon == "cycle" and value is not None:
            if isinstance(value, (int, float, bool)):
                raise ValueError(f"Invalid cycle specification: {value!r}")
            if not hasattr(value, "by_key"):
                from .colors import Cycle

                try:
                    Cycle(value)
                except Exception as exc:
                    raise ValueError(f"Invalid cycle specification: {value!r}") from exc
        super().__setitem__(canon, value)
        self._explicit.add(canon)
        object.__setattr__(self, "_theme_override_cache", None)
        if canon in _TICK_PROPAGATION:
            for sub in _TICK_PROPAGATION[canon]:
                super().__setitem__(sub, value)
                self._explicit.add(sub)
        if self._context_stack:
            self._context_stack[-1][canon] = value
            if canon in _TICK_PROPAGATION:
                for sub in _TICK_PROPAGATION[canon]:
                    self._context_stack[-1][sub] = value

    def __delitem__(self, key: str) -> None:
        canon = _canonical_key(key)
        super().__delitem__(canon)
        self._explicit.discard(canon)
        object.__setattr__(self, "_theme_override_cache", None)

    def __contains__(self, key: object) -> bool:
        if isinstance(key, str):
            return super().__contains__(_canonical_key(key))
        return super().__contains__(key)

    def __getattr__(self, attr: str) -> Any:
        if attr.startswith("_"):
            raise AttributeError(attr)
        canon = _canonical_key(attr)
        if super().__contains__(canon):
            return super().__getitem__(canon)
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute or rc key {attr!r}"
        )

    def __setattr__(self, attr: str, value: Any) -> None:
        if attr.startswith("_") or attr in type(self).__dict__:
            object.__setattr__(self, attr, value)
        else:
            self[attr] = value

    def get(self, key: str, default: Any = None) -> Any:
        """Return the value for ``key`` (resolving aliases) or ``default`` if absent.

        Parameters
        ----------
        key : str
            Configuration key name or alias.
        default : Any, default: None
            Fallback value returned when ``key`` is not present.

        Returns
        -------
        Any
            Configured value for ``key``, or ``default``.
        """
        canon = _canonical_key(key)
        return super().get(canon, default)

    def pop(self, key: str, default: Any = _MISSING) -> Any:
        """Remove ``key`` (resolving aliases) and return its value.

        Parameters
        ----------
        key : str
            Configuration key name or alias to remove.
        default : Any, optional
            Fallback value returned when ``key`` is absent. Raises ``KeyError``
            when omitted and ``key`` is missing.

        Returns
        -------
        Any
            Removed value for ``key``, or ``default`` if provided.
        """
        canon = _canonical_key(key)
        self._explicit.discard(canon)
        object.__setattr__(self, "_theme_override_cache", None)
        if default is _MISSING:
            return super().pop(canon)
        return super().pop(canon, default)

    def setdefault(self, key: str, default: Any = None) -> Any:
        """Insert ``key`` with ``default`` if absent and return its value.

        Parameters
        ----------
        key : str
            Configuration key name or alias.
        default : Any, default: None
            Value stored under ``key`` if ``key`` is not currently present.

        Returns
        -------
        Any
            Existing or newly inserted value for ``key``.
        """
        canon = _canonical_key(key)
        if canon not in self:
            self[canon] = default
        return self[canon]

    def update(self, *args: Any, **kwargs: Any) -> None:
        """Update multiple configuration keys from a mapping/iterable and keyword arguments.

        Parameters
        ----------
        *args : Mapping[str, Any] or Iterable[tuple[str, Any]]
            Optional single mapping or iterable of ``(key, value)`` pairs.
        **kwargs : Any
            Additional ``key=value`` pairs validated and stored via ``__setitem__``.

        Raises
        ------
        TypeError
            If more than one positional argument is supplied.
        """
        if len(args) > 1:
            raise TypeError(
                f"update expected at most 1 positional argument, got {len(args)}"
            )
        if args:
            other = args[0]
            items = other.items() if isinstance(other, Mapping) else other
            for key, value in items:
                self[key] = value
        for key, value in kwargs.items():
            self[key] = value

    def find(self, key: str, context: bool = False) -> Any:
        """Return a single setting value, or ``None`` if absent.

        Parameters
        ----------
        key : str
            Configuration key name or alias.
        context : bool, default: False
            If ``True``, search only active ``rc.context(...)`` overrides and
            return ``None`` if ``key`` was not set within any active context.

        Returns
        -------
        Any
            Resolved configuration value or ``None``.
        """
        canon = _canonical_key(key)
        if context:
            for ctx_dict in reversed(self._context_stack):
                if canon in ctx_dict:
                    return ctx_dict[canon]
            return None
        return super().get(canon, None)

    def fill(self, props: Mapping[str, Any], context: bool = False) -> dict[str, Any]:
        """Resolve ``{target_kwarg: rc_key}`` mappings into a new dict of current rc values.

        Parameters
        ----------
        props : Mapping[str, Any]
            Mapping from destination keyword name to rc key string.
        context : bool, default: False
            If ``True``, look up values only in active ``rc.context(...)`` scopes.

        Returns
        -------
        dict[str, Any]
            Dictionary containing resolved non-``None`` values keyed by target name.

        Raises
        ------
        TypeError
            If ``props`` is not a ``Mapping``.
        """
        if not isinstance(props, Mapping):
            raise TypeError(
                f"fill expects a mapping of target keys to rc keys, got {type(props).__name__}"
            )
        out: dict[str, Any] = {}
        for target_key, rc_key in props.items():
            if isinstance(rc_key, str):
                val = self.find(rc_key, context=context)
                if val is not None:
                    out[str(target_key)] = val
        return out

    def category(
        self,
        prefix: str,
        *,
        trimcat: bool = True,
        context: bool = False,
    ) -> dict[str, Any]:
        """Return settings beginning with ``prefix + '.'`` (with ``prefix.`` trimmed by default).

        Parameters
        ----------
        prefix : str
            Leading category namespace (for example ``"axes"``, ``"grid"``, or
            ``"font"``).
        trimcat : bool, default: True
            If ``True``, strip the leading ``"<prefix>."`` from returned keys.
        context : bool, default: False
            If ``True``, include only keys modified in an active ``rc.context``.

        Returns
        -------
        dict[str, Any]
            Dictionary of matching rc settings.
        """
        cat = str(prefix).strip().rstrip(".")
        head = f"{cat}."
        out: dict[str, Any] = {}
        for k in self:
            if not isinstance(k, str) or not k.startswith(head):
                continue
            val = self.find(k, context=context)
            if val is None:
                continue
            out_key = k[len(head) :] if trimcat else k
            out[out_key] = val
        return out

    def save(
        self,
        path: str | os.PathLike[str] | None = None,
        user: bool = True,
        comment: bool = True,
    ) -> Path:
        """Save current configuration to a ``plotatorc`` YAML-like ``key: value`` file.

        Parameters
        ----------
        path : str or os.PathLike[str], optional
            Destination file or directory path. Defaults to ``./plotatorc``; if
            a directory is passed, writes ``<dir>/plotatorc``.
        user : bool, default: True
            If ``True``, emit modified user settings uncommented at the top of
            the file before default entries.
        comment : bool, default: True
            If ``True``, prefix unmodified default entries with ``"# "``.

        Returns
        -------
        pathlib.Path
            Resolved path to the written ``plotatorc`` file.
        """
        target = (
            Path("plotatorc")
            if path is None
            else Path(os.path.expanduser(os.fspath(path)))
        )
        if target.is_dir():
            target = target / "plotatorc"
        target.parent.mkdir(parents=True, exist_ok=True)

        changed = self.changed if user else {}
        lines = ["# Plotato runtime configuration (plotatorc)\n"]
        if changed:
            lines.append("# Modified settings\n")
            for k in sorted(changed):
                lines.append(f"{k}: {_format_rc_value(changed[k])}\n")
            lines.append("\n")

        lines.append("# Default settings\n")
        for k in sorted(_DEFAULT_RC):
            if k in changed:
                continue
            prefix = "# " if comment else ""
            lines.append(f"{prefix}{k}: {_format_rc_value(_DEFAULT_RC[k])}\n")

        target.write_text("".join(lines), encoding="utf-8")
        return target

    def load(self, path: str | os.PathLike[str] | None = None) -> RcConfigurator:
        """Load settings from a ``plotatorc`` or ``ultraplotrc`` ``key: value`` file.

        Parameters
        ----------
        path : str or os.PathLike[str], optional
            Explicit path to a configuration file. When ``None``, searches
            standard project and home-directory locations and silently returns
            ``self`` if none exist.

        Returns
        -------
        RcConfigurator
            This configurator instance updated in place.

        Raises
        ------
        FileNotFoundError
            If an explicit ``path`` is supplied and does not exist.
        """
        if path is not None:
            target = Path(os.path.expanduser(os.fspath(path)))
            if not target.is_file():
                raise FileNotFoundError(f"rc file not found: {target}")
        else:
            candidates = [
                Path("plotatorc"),
                Path(".plotatorc"),
                Path("ultraplotrc"),
                Path.home() / ".plotatorc",
                Path.home() / ".config" / "plotato" / "plotatorc",
                Path.home() / ".plotato" / "plotatorc",
                Path.home() / ".ultraplot" / "ultraplotrc",
                Path.home() / ".ultraplotrc",
            ]
            target = next((p for p in candidates if p.is_file()), None)  # type: ignore[assignment]
            if target is None:
                return self

        text = target.read_text(encoding="utf-8")
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                continue
            k_part, v_part = line.split(":", 1)
            key = k_part.strip()
            if not key:
                continue
            try:
                self[key] = _parse_rc_scalar(v_part)
            except Exception:
                continue
        return self

    def reset(self) -> RcConfigurator:
        """Restore all ``rc`` settings to their built-in UltraPlot defaults.

        Returns
        -------
        RcConfigurator
            This configurator instance after clearing overrides and caches.
        """
        dict.clear(self)
        dict.update(self, _DEFAULT_RC)
        self._explicit.clear()
        object.__setattr__(self, "_theme_override_cache", None)
        return self

    def context(self, *args: Any, **kwargs: Any) -> _RcContext:
        """Temporarily override ``rc`` settings inside a ``with rc.context(...):`` block.

        Accepts a mapping/iterable positional argument, keyword arguments, or
        both, and restores previous values and explicitness flags on exit.

        Parameters
        ----------
        *args : Mapping[str, Any] or Iterable[tuple[str, Any]]
            Optional single mapping or iterable of ``(key, value)`` overrides.
        **kwargs : Any
            Additional keyword overrides (for example ``grid=True`` or
            ``cycle="okabe"``).

        Returns
        -------
        _RcContext
            Context manager applying the requested temporary rc overrides.

        Raises
        ------
        TypeError
            If more than one positional argument is supplied.
        """
        if len(args) > 1:
            raise TypeError(
                f"context expected at most 1 positional argument, got {len(args)}"
            )
        updates: dict[str, Any] = {}
        if args:
            other = args[0]
            items = other.items() if isinstance(other, Mapping) else other
            for key, value in items:
                updates[_canonical_key(key)] = value
        for key, value in kwargs.items():
            updates[_canonical_key(key)] = value
        return _RcContext(self, updates)

    def _is_modified(self, *keys: str) -> tuple[bool, Any]:
        for k in keys:
            canon = _canonical_key(k)
            if self.is_explicit(canon) or (
                canon in self
                and canon in _DEFAULT_RC
                and self[canon] != _DEFAULT_RC[canon]
            ):
                return True, self[canon]
        return False, None

    def to_theme_override(self) -> dict[str, Any]:
        """Return a dict of explicitly modified theme-relevant keys for ``FigureHandle.set_theme_override``.

        Converts font sizes and colorbar widths into points, expands generic
        font families, and resolves cycle/colormap names into Rust theme fields.

        Returns
        -------
        dict[str, Any]
            Dictionary of modified theme override fields ready for the native
            Plotato engine.
        """
        cached = self._theme_override_cache
        if cached is not None:
            return dict(cached)

        from .colors import resolve_cmap_name, resolve_cycle_spec
        from .units import units

        out: dict[str, Any] = {}

        base_fs = self.get("font.size", 9.0)
        base_fs_pt = (
            float(base_fs)
            if isinstance(base_fs, (int, float)) and not isinstance(base_fs, bool)
            else 9.0
        )

        def _coerce_pt(val: Any) -> float:
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return float(val)
            if isinstance(val, str):
                low = val.strip().lower()
                if low in _FONT_SCALINGS:
                    return base_fs_pt * _FONT_SCALINGS[low]
                return float(units(val, numeric="pt", dest="pt", fontsize=base_fs_pt))
            return float(val)

        def _set_pt(out_key: str, *rc_keys: str) -> None:
            mod, val = self._is_modified(*rc_keys)
            if mod and val is not None:
                out[out_key] = _coerce_pt(val)

        def _set_float(out_key: str, *rc_keys: str) -> None:
            mod, val = self._is_modified(*rc_keys)
            if mod and val is not None:
                out[out_key] = float(val)

        def _set_bool(out_key: str, *rc_keys: str) -> None:
            mod, val = self._is_modified(*rc_keys)
            if mod and val is not None:
                out[out_key] = bool(val)

        def _set_str(out_key: str, *rc_keys: str) -> None:
            mod, val = self._is_modified(*rc_keys)
            if mod and val is not None:
                out[out_key] = str(val)

        _set_pt("font_size", "font.size")
        _set_pt("title_size", "title.size")
        _set_str("title_weight", "title.weight", "axes.titleweight")
        _set_str("title_color", "title.color", "axes.titlecolor")
        # Label / legend text ink: `label.color` (alias `axes.labelcolor`) wins over the
        # generic `text.color`; `text.color` also tints titles unless they are set directly.
        from .colors import _normalize_color_string

        def _norm_text_color(val: Any) -> str | None:
            if val is None:
                return None
            if isinstance(val, str) and val.strip().lower() in ("none", ""):
                return None
            try:
                return _normalize_color_string(val)
            except ValueError:
                return None

        mod_lc, val_lc = self._is_modified("label.color", "axes.labelcolor")
        mod_tc, val_tc = self._is_modified("text.color")
        text_col = _norm_text_color(val_tc) if mod_tc else None
        label_col = _norm_text_color(val_lc) if mod_lc else None
        if label_col is not None:
            out["label_color"] = label_col
        elif text_col is not None:
            out["label_color"] = text_col
        if text_col is not None and "title_color" not in out:
            mod_title, _ = self._is_modified("title.color", "axes.titlecolor")
            if not mod_title:
                out["title_color"] = text_col
        _set_pt("label_size", "label.size")
        _set_pt("label_pad", "label.pad", "axes.labelpad")
        _set_pt("suptitle_size", "figure.titlesize", "suptitle.size")
        _set_str("suptitle_weight", "figure.titleweight", "suptitle.weight")
        _set_pt("suptitle_pad", "suptitle.pad")
        _set_str("suptitle_color", "suptitle.color")
        _set_pt("abc_size", "abc.size")
        _set_str("abc_weight", "abc.weight")
        _set_str("abc_color", "abc.color")
        _set_pt(
            "tick_label_size", "tick.labelsize", "xtick.labelsize", "ytick.labelsize"
        )
        _set_float("axes_linewidth", "axes.linewidth")
        _set_str("axes_edgecolor", "axes.edgecolor")
        _set_str("axes_facecolor", "facecolor")
        mod_fig_fc, val_fig_fc = self._is_modified("figure.facecolor")
        if mod_fig_fc and val_fig_fc is not None:
            if isinstance(val_fig_fc, str) and val_fig_fc.strip().startswith("#"):
                out["figure_facecolor"] = val_fig_fc
            else:
                from ._figure_helpers import _normalize_figure_facecolor

                norm_fig_fc = _normalize_figure_facecolor(val_fig_fc)
                if norm_fig_fc is not None:
                    out["figure_facecolor"] = norm_fig_fc
        _set_str("grid_color", "grid.color")
        _set_float("grid_alpha", "grid.alpha")
        _set_float("grid_linewidth", "grid.linewidth", "grid.width")
        _set_str(
            "grid_linestyle", "grid.linestyle", "grid.style", "grid.major.linestyle"
        )
        _set_float("grid_minor_alpha", "gridminor.alpha")
        _set_float("line_width", "linewidth")
        _set_float(
            "tick_major_size", "tick.len", "xtick.major.size", "ytick.major.size"
        )
        _set_float("tick_minor_size", "xtick.minor.size", "ytick.minor.size")
        _set_bool(
            "tick_minor_visible",
            "tick.minor",
            "xtick.minor.visible",
            "ytick.minor.visible",
        )
        _set_str("tick_direction", "tick.dir", "xtick.direction", "ytick.direction")
        _set_bool("legend_frameon", "legend.frameon")
        _set_pt("legend_font_size", "legend.fontsize")
        _set_float("colorbar_pad_em", "colorbar.pad")
        _set_bool("spines_top", "axes.spines.top")
        _set_bool("spines_right", "axes.spines.right")
        _set_bool("spines_bottom", "axes.spines.bottom")
        _set_bool("spines_left", "axes.spines.left")
        _set_bool("axes_grid", "grid")
        _set_bool("axes_grid_minor", "gridminor")

        mod_which, val_which = self._is_modified("grid.which")
        if mod_which and isinstance(val_which, str):
            w = val_which.strip().lower()
            if w == "both":
                out.setdefault("axes_grid", True)
                out.setdefault("axes_grid_minor", True)
            elif w == "minor":
                out.setdefault("axes_grid_minor", True)

        mod_cb_w, val_cb_w = self._is_modified("colorbar.width")
        if mod_cb_w and val_cb_w is not None:
            out["colorbar_width_pt"] = float(
                units(val_cb_w, numeric="in", dest="pt", fontsize=base_fs_pt)
            )

        mod_ff, val_ff = self._is_modified("font.family")
        mod_serif, _ = self._is_modified("font.serif")
        mod_sans, _ = self._is_modified("font.sans-serif")
        mod_mono, _ = self._is_modified("font.monospace")
        if (mod_ff or mod_serif or mod_sans or mod_mono) and self.get(
            "font.family"
        ) is not None:
            raw_ff = (
                val_ff if (mod_ff and val_ff is not None) else self.get("font.family")
            )
            if isinstance(raw_ff, Sequence) and not isinstance(raw_ff, (str, bytes)):
                tokens = [str(x).strip() for x in raw_ff if str(x).strip()]
            else:
                tokens = [t.strip() for t in str(raw_ff).split(",") if t.strip()]
            generic_map = {
                "serif": "font.serif",
                "sans-serif": "font.sans-serif",
                "sans": "font.sans-serif",
                "monospace": "font.monospace",
                "mono": "font.monospace",
            }
            expanded: list[str] = []
            seen: set[str] = set()

            def _push(name: str) -> None:
                n = name.strip().strip("'\"")
                if n and n.lower() not in seen:
                    seen.add(n.lower())
                    expanded.append(n)

            if tokens:
                first_rc_key = generic_map.get(tokens[0].lower())
                if first_rc_key is not None:
                    for tok in tokens:
                        rc_list_key = generic_map.get(tok.lower())
                        if rc_list_key is not None:
                            fam_list = self.get(rc_list_key)
                            if isinstance(fam_list, Sequence) and not isinstance(
                                fam_list, (str, bytes)
                            ):
                                for item in fam_list:
                                    _push(str(item))
                            elif isinstance(fam_list, str):
                                for item in fam_list.split(","):
                                    _push(item)
                            _push(tok)
                        else:
                            _push(tok)
                    if expanded:
                        out["font_family"] = ", ".join(expanded)
                elif mod_ff:
                    for tok in tokens:
                        _push(tok)
                    if expanded:
                        out["font_family"] = ", ".join(expanded)

        mod_cyc, val_cyc = self._is_modified("cycle")
        if mod_cyc and val_cyc is not None:
            out["cycle"] = resolve_cycle_spec(val_cyc)

        mod_cseq, val_cseq = self._is_modified("cmap")
        if mod_cseq and val_cseq is not None:
            out["cmap_sequential"] = resolve_cmap_name(val_cseq)

        mod_cdiv, val_cdiv = self._is_modified("cmap.diverging")
        if mod_cdiv and val_cdiv is not None:
            out["cmap_diverging"] = resolve_cmap_name(val_cdiv)

        object.__setattr__(self, "_theme_override_cache", dict(out))
        return out

    def to_dict(self) -> dict[str, Any]:
        """Return a plain ``dict`` snapshot of the current configuration.

        Returns
        -------
        dict[str, Any]
            Shallow copy of all active rc key-value pairs.
        """
        return dict(self)

    def __iter__(self) -> Iterator[str]:
        return super().__iter__()

    def __repr__(self) -> str:
        return f"rc({super().__repr__()})"


def load_plotatorc(path: str | os.PathLike[str] | None = None) -> RcConfigurator:
    """Explicitly load a ``plotatorc`` file into the global ``rc`` configurator.

    Parameters
    ----------
    path : str or os.PathLike[str], optional
        Path to the ``plotatorc`` file. Searches default locations when ``None``.

    Returns
    -------
    RcConfigurator
        The global ``rc`` configurator updated with settings from the file.
    """
    return rc.load(path)


def load_ultraplotrc(path: str | os.PathLike[str] | None = None) -> RcConfigurator:
    """Explicitly load an ``ultraplotrc`` file into the global ``rc`` configurator.

    Parameters
    ----------
    path : str or os.PathLike[str], optional
        Path to the ``ultraplotrc`` file. Searches default locations when ``None``.

    Returns
    -------
    RcConfigurator
        The global ``rc`` configurator updated with settings from the file.
    """
    return rc.load(path)


def load_user_rc(
    configurator: RcConfigurator | None = None,
    *,
    home_dir: str | os.PathLike[str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
) -> list[Path]:
    """Load user and project ``plotatorc`` / ``ultraplotrc`` files into ``configurator``.

    Searches (in increasing precedence):
    ``~/.ultraplot/ultraplotrc``, ``~/.ultraplotrc``,
    ``~/.config/plotato/plotatorc``, ``~/.plotato/plotatorc``, ``~/.plotatorc``,
    ``./ultraplotrc``, ``./.ultraplotrc``,
    ``./plotatorc``, ``./.plotatorc``,
    and finally the path in ``$PLOTATORC`` if set.

    Respects ``PLOTATO_NO_RC=1`` and never fails if files are absent or contain
    unknown keys. If ``backend`` is configured on the global ``rc``, syncs the
    active rendering backend.

    Parameters
    ----------
    configurator : RcConfigurator, optional
        Target configurator to populate. Defaults to the global ``rc`` instance.
    home_dir : str or os.PathLike[str], optional
        Override for the user's home directory (useful for isolated tests).
    cwd : str or os.PathLike[str], optional
        Override for the current working directory when searching project files.

    Returns
    -------
    list[pathlib.Path]
        Ordered list of configuration file paths actually found and loaded.
    """
    if os.environ.get("PLOTATO_NO_RC", "").strip().lower() in _TRUTHY_ENV:
        return []

    target_rc = rc if configurator is None else configurator
    home = (
        Path.home()
        if home_dir is None
        else Path(os.path.expanduser(os.fspath(home_dir)))
    )
    local = Path.cwd() if cwd is None else Path(os.path.expanduser(os.fspath(cwd)))

    candidates = [
        home / ".ultraplot" / "ultraplotrc",
        home / ".ultraplotrc",
        home / ".config" / "plotato" / "plotatorc",
        home / ".plotato" / "plotatorc",
        home / ".plotatorc",
        local / "ultraplotrc",
        local / ".ultraplotrc",
        local / "plotatorc",
        local / ".plotatorc",
    ]
    env_rc = os.environ.get("PLOTATORC", "").strip()
    if env_rc:
        candidates.append(Path(os.path.expanduser(env_rc)))

    loaded: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if resolved in seen:
            continue
        seen.add(resolved)
        if not candidate.is_file():
            continue
        try:
            target_rc.load(candidate)
            loaded.append(candidate)
        except Exception:
            continue

    # Sync configured backend on global rc if explicitly set in any loaded rcfile
    if target_rc is rc and loaded and target_rc.is_explicit("backend"):
        backend_val = target_rc.get("backend")
        if isinstance(backend_val, str) and backend_val.strip():
            try:
                from . import backends as _backends_mod

                _backends_mod.set_backend(backend_val.strip())
            except Exception:
                pass
    return loaded


rc = RcConfigurator()
rc_ultraplot = _RcSubView(
    rc,
    "rc_ultraplot",
    _ULTRAPLOT_RC_KEYS,
    extra_aliases={"abcloc": "abc.loc", "refwidth": "subplots.refwidth"},
)
rc_matplotlib = _RcSubView(rc, "rc_matplotlib", _MATPLOTLIB_RC_KEYS)

__all__ = [
    "rc",
    "rc_ultraplot",
    "rc_matplotlib",
    "RcConfigurator",
    "load_plotatorc",
    "load_ultraplotrc",
    "load_user_rc",
]
