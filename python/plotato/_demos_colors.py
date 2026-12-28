"""Named color, channel, and colorspace visual showcase utilities."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from . import hsluv as _hsluv
from ._demos_catalog import _BASE_COLORS, _OPEN_COLORS
from ._demos_swatches import (
    _ensure_grid,
    _hcl_to_srgb_clamped,
    _normalize_filter_terms,
    _resolve_cmap_for_channels,
)
from .axes import Axes
from .colors import (
    _CUSTOM_COLORS,
    _NAMED_COLORS,
    Colormap,
    contrasting_text_color,
    to_hex,
    to_xyz,
)
from .figure import AxesGrid, Figure, subplots


def _sort_colors_by_hcl(
    entries: Sequence[tuple[str, str]],
    nhues: int,
    minsat: float,
) -> list[tuple[str, str]]:
    """Group colors into neutral + `nhues - 1` HCL hue bins sorted by luminance."""
    n_bins = max(2, int(nhues))
    breakpoints = np.linspace(0.0, 360.0, n_bins)
    buckets: list[list[tuple[str, str, float]]] = [[] for _ in range(n_bins)]

    for name, hex_col in entries:
        h, c, lum = to_xyz(hex_col, space="hcl")
        if c <= float(minsat):
            bin_idx = 0
        else:
            idx = int(np.searchsorted(breakpoints[1:-1], h, side="right")) + 1
            bin_idx = min(n_bins - 1, max(1, idx))
        buckets[bin_idx].append((name, hex_col, lum))

    ordered: list[tuple[str, str]] = []
    for bucket in buckets:
        bucket.sort(key=lambda item: item[2], reverse=True)
        ordered.extend((name, hex_col) for name, hex_col, _ in bucket)
    return ordered


def _render_color_swatches(
    ax: Axes,
    entries: Sequence[tuple[str, str]],
    *,
    ncols: int,
    title: str,
) -> None:
    nrows = max(1, int(math.ceil(len(entries) / float(ncols))))
    fsize = 5.4 if len(entries) > 80 else 6.4
    for idx, (name, hex_col) in enumerate(entries):
        col_i = idx % ncols
        row_i = idx // ncols
        y_pos = float(nrows - 1 - row_i)
        x_pos = float(col_i)
        ax.add_rect(
            (x_pos + 0.05, y_pos + 0.12),
            0.90,
            0.76,
            facecolor=hex_col,
            edgecolor="#22252a",
            edgewidth=0.4,
        )
        ax.text(
            x_pos + 0.5,
            y_pos + 0.50,
            name,
            color=contrasting_text_color(hex_col),
            fontsize=fsize,
            ha="center",
        )
    ax.format(
        xlim=(0.0, float(ncols)),
        ylim=(0.0, float(nrows)),
        xticks=[],
        yticks=[],
        spines=False,
        title=title,
        margin=0.01,
    )


def show_colors(
    colors: Mapping[str, object] | Sequence[object] | None = None,
    *,
    nhues: int = 17,
    minsat: float = 10.0,
    include: str | Iterable[str] | None = None,
    ignore: str | Iterable[str] | None = None,
    **kwargs: Any,
) -> tuple[Figure, AxesGrid]:
    """Display named, Open Color, CSS4, base, or custom colors sorted by HCL hue and luminance.

    Parameters
    ----------
    colors : Mapping or sequence of color, optional
        Custom color mapping ``{name: color}`` or sequence of color specs to display
        instead of built-in named color tables.
    nhues : int, default 17
        Number of HCL hue sorting bins (neutral grays plus ``nhues - 1`` hue sectors).
    minsat : float, default 10.0
        Minimum HCL chroma threshold below which colors are grouped into the neutral bin.
    include : str or iterable of str, optional
        Named color subsets to include (``"base"``, ``"opencolor"``, ``"css4"``, ``"custom"``).
    ignore : str or iterable of str, optional
        Named color subsets to omit from the gallery.
    **kwargs : Any
        Layout keyword arguments forwarded to :func:`~plotato.subplots` (such as
        ``ncols``, ``refwidth``, ``ref_aspect``, ``title``, and ``suptitle``).

    Returns
    -------
    tuple of (Figure, AxesGrid)
        The generated color swatch gallery figure and axes grid.

    Examples
    --------
    >>> import plotato as plt
    >>> palette = {"Ocean": "#0072b2", "Amber": "#e69f00", "Teal": "#009e73", "Rose": "#cc79a7"}
    >>> fig, axs = plt.show_colors(palette, ncols=4)
    >>> assert len(axs) == 1 and len(fig.to_svg()) > 0
    """
    include_terms = _normalize_filter_terms(include)
    ignore_terms = _normalize_filter_terms(ignore)
    ncols_kw = kwargs.pop("ncols", None)

    if colors is not None:
        raw_entries = (
            [(str(k), to_hex(v)) for k, v in colors.items()]
            if isinstance(colors, Mapping)
            else [(str(c), to_hex(c)) for c in colors]
        )
        entries = _sort_colors_by_hcl(raw_entries, nhues=nhues, minsat=minsat)
        if not entries:
            raise ValueError("No colors matched the specified filter")
        ncols = (
            max(1, int(ncols_kw))
            if ncols_kw is not None
            else (8 if len(entries) > 48 else 6)
        )
        nrows = max(1, int(math.ceil(len(entries) / float(ncols))))
        refwidth = kwargs.pop("refwidth", 7.5)
        ref_aspect = kwargs.pop(
            "ref_aspect", max(0.45, float(ncols) / max(1.0, nrows * 0.42))
        )
        title = kwargs.pop("title", "Custom colors")
        fig, ax = subplots(1, 1, refwidth=refwidth, ref_aspect=ref_aspect, **kwargs)
        assert isinstance(ax, Axes)
        _render_color_swatches(ax, entries, ncols=ncols, title=title)
        return fig, _ensure_grid(ax)

    subsets: dict[str, tuple[str, dict[str, str]]] = {
        "base": ("Base colors", dict(_BASE_COLORS)),
        "opencolor": ("Open Color", dict(_OPEN_COLORS)),
        "css4": (
            "CSS4 colors",
            {
                k: v
                for k, v in _NAMED_COLORS.items()
                if len(k) > 1 and not k.startswith("tab:")
            },
        ),
    }
    if _CUSTOM_COLORS:
        subsets["custom"] = (
            "Custom colors",
            {k: to_hex(v) for k, v in _CUSTOM_COLORS.items()},
        )

    if include_terms is None and ignore_terms is None:
        active_cats = [
            c for c in ("base", "opencolor", "css4", "custom") if c in subsets
        ]
    else:
        active_cats = [
            c
            for c in subsets
            if (include_terms is None or c in include_terms)
            and (ignore_terms is None or c not in ignore_terms)
        ]

    panels: list[tuple[str, list[tuple[str, str]]]] = []
    for cat in active_cats:
        cat_title, cat_map = subsets[cat]
        sorted_cat = _sort_colors_by_hcl(
            list(cat_map.items()), nhues=nhues, minsat=minsat
        )
        if sorted_cat:
            panels.append((cat_title, sorted_cat))

    if not panels:
        raise ValueError("No colors matched the specified filter")

    ncols = max(1, int(ncols_kw)) if ncols_kw is not None else 12
    hratios = [
        max(0.8, float(math.ceil(len(p_entries) / float(ncols))) * 0.28)
        for _, p_entries in panels
    ]
    refwidth = float(kwargs.pop("refwidth", 8.5))
    ref_aspect = float(kwargs.pop("ref_aspect", 3.6))
    suptitle = kwargs.pop("suptitle", "Plotato Colors (Sorted by HCL Hue & Luminance)")
    kwargs.pop("title", None)

    fig, raw_axs = subplots(
        len(panels),
        1,
        refwidth=refwidth,
        ref_aspect=ref_aspect,
        height_ratios=hratios,
        share=False,
        span=False,
        suptitle=suptitle,
        **kwargs,
    )
    axs = _ensure_grid(raw_axs)
    for ax, (cat_title, p_entries) in zip(axs, panels):
        _render_color_swatches(ax, p_entries, ncols=ncols, title=cat_title)
    return fig, axs


def show_channels(
    *cmaps: str | Colormap,
    N: int = 256,
    rgb: bool = False,
    saturation: bool = True,
    maxsat: float = 500.0,
    **kwargs: Any,
) -> tuple[Figure, AxesGrid]:
    """Plot perceptual Hue, Chroma, Luminance, saturation (and optional R/G/B) channels for colormaps.

    Parameters
    ----------
    *cmaps : str or Colormap
        One or more colormap names or :class:`~plotato.Colormap` objects to analyze.
    N : int, default 256
        Number of sample points evaluated uniformly across ``[0, 1]``.
    rgb : bool, default False
        Include additional Red, Green, and Blue sRGB channel diagnostic panels.
    saturation : bool, default True
        Include HSLuv and HPLuv perceptual saturation diagnostic panels.
    maxsat : float, default 500.0
        Upper y-axis cap applied to the Chroma and HPLuv saturation panels.
    **kwargs : Any
        Layout keyword arguments forwarded to :func:`~plotato.subplots` (such as
        ``refwidth``, ``ref_aspect``, and ``suptitle``).

    Returns
    -------
    tuple of (Figure, AxesGrid)
        Diagnostic channel-analysis figure (with bottom colormap reference bars) and axes grid.

    Examples
    --------
    >>> import plotato as plt
    >>> fig, axs = plt.show_channels("Viridis", "Cividis", N=64, saturation=False)
    >>> assert len(axs) == 3 and len(fig.to_svg()) > 0
    """
    if not cmaps:
        raise ValueError(
            "show_channels() requires at least one positional colormap argument"
        )
    n_pts = max(2, int(N))
    targets = cmaps
    resolved = [_resolve_cmap_for_channels(item, n_pts) for item in targets]

    # Build panel layout matching requested channels
    if saturation and rgb:
        mosaic = [
            [1, 1, 2, 2, 3, 3],
            [0, 4, 4, 5, 5, 0],
            [6, 6, 7, 7, 8, 8],
        ]
        channel_specs = [
            ("Hue (deg)", (0.0, 360.0), [0, 90, 180, 270, 360]),
            ("Chroma", None, None),
            ("Luminance (%)", (0.0, 100.0), [0, 25, 50, 75, 100]),
            ("HSLuv Saturation (%)", (0.0, 100.0), [0, 25, 50, 75, 100]),
            ("HPLuv Saturation (%)", None, None),
            ("Red", (-0.03, 1.03), [0.0, 0.25, 0.5, 0.75, 1.0]),
            ("Green", (-0.03, 1.03), [0.0, 0.25, 0.5, 0.75, 1.0]),
            ("Blue", (-0.03, 1.03), [0.0, 0.25, 0.5, 0.75, 1.0]),
        ]
    elif saturation:
        mosaic = [
            [1, 1, 2, 2, 3, 3],
            [0, 4, 4, 5, 5, 0],
        ]
        channel_specs = [
            ("Hue (deg)", (0.0, 360.0), [0, 90, 180, 270, 360]),
            ("Chroma", None, None),
            ("Luminance (%)", (0.0, 100.0), [0, 25, 50, 75, 100]),
            ("HSLuv Saturation (%)", (0.0, 100.0), [0, 25, 50, 75, 100]),
            ("HPLuv Saturation (%)", None, None),
        ]
    elif rgb:
        mosaic = [[1, 2, 3], [4, 5, 6]]
        channel_specs = [
            ("Hue (deg)", (0.0, 360.0), [0, 90, 180, 270, 360]),
            ("Chroma", None, None),
            ("Luminance (%)", (0.0, 100.0), [0, 25, 50, 75, 100]),
            ("Red", (-0.03, 1.03), [0.0, 0.25, 0.5, 0.75, 1.0]),
            ("Green", (-0.03, 1.03), [0.0, 0.25, 0.5, 0.75, 1.0]),
            ("Blue", (-0.03, 1.03), [0.0, 0.25, 0.5, 0.75, 1.0]),
        ]
    else:
        mosaic = [[1, 2, 3]]
        channel_specs = [
            ("Hue (deg)", (0.0, 360.0), [0, 90, 180, 270, 360]),
            ("Chroma", None, None),
            ("Luminance (%)", (0.0, 100.0), [0, 25, 50, 75, 100]),
        ]

    refwidth = kwargs.pop("refwidth", 1.7 if len(mosaic[0]) >= 6 else 2.8)
    ref_aspect = kwargs.pop("ref_aspect", 1.35)
    title_names = ", ".join(disp for disp, _, _ in resolved)
    suptitle = kwargs.pop("suptitle", f"Colormap Channels: {title_names}")

    fig, raw_axs = subplots(
        mosaic,
        refwidth=refwidth,
        ref_aspect=ref_aspect,
        share=False,
        span=False,
        suptitle=suptitle,
        **kwargs,
    )
    axs = _ensure_grid(raw_axs)

    ts = np.linspace(0.0, 1.0, n_pts)
    max_chroma = 100.0
    max_hpl_sat = 100.0
    sat_cap = max(100.0, float(maxsat))
    single_cmap = len(resolved) == 1

    for disp_name, cmap_arg, rgbs in resolved:
        hues = np.empty(n_pts, dtype=np.float64)
        chromas = np.empty(n_pts, dtype=np.float64)
        lums = np.empty(n_pts, dtype=np.float64)
        hsl_sats = np.empty(n_pts, dtype=np.float64)
        hpl_sats = np.empty(n_pts, dtype=np.float64)

        for i in range(n_pts):
            rgb_t = (float(rgbs[i, 0]), float(rgbs[i, 1]), float(rgbs[i, 2]))
            h, c, lum = to_xyz(rgb_t, space="hcl")
            hues[i] = h
            chromas[i] = c
            lums[i] = lum
            hsl_sats[i] = _hsluv.rgb_to_hsluv(rgb_t)[1]
            hpl_sats[i] = _hsluv.rgb_to_hpluv(rgb_t)[1]

        max_chroma = min(sat_cap, max(max_chroma, float(np.max(chromas)) * 1.05))
        max_hpl_sat = min(sat_cap, max(max_hpl_sat, float(np.max(hpl_sats)) * 1.05))

        series_list: list[np.ndarray] = [hues, chromas, lums]
        if saturation:
            series_list.extend([hsl_sats, hpl_sats])
        if rgb:
            series_list.extend([rgbs[:, 0], rgbs[:, 1], rgbs[:, 2]])

        for ax, vals in zip(axs, series_list):
            if single_cmap:
                ax.scatter(ts, vals, c=ts, cmap=cmap_arg, s=16.0)
            else:
                ax.plot(ts, vals, linewidth=1.45, label=disp_name)

    for ax, (ch_title, ylim, yticks) in zip(axs, channel_specs):
        if ylim is not None:
            eff_ylim = ylim
        elif "HPLuv" in ch_title:
            eff_ylim = (0.0, max_hpl_sat)
        else:
            eff_ylim = (0.0, max_chroma)
        ax.format(
            title=ch_title,
            xlim=(0.0, 1.0),
            ylim=eff_ylim,
            yticks=yticks,
            xlabel="Position",
            grid=True,
        )

    if not single_cmap:
        axs.flat[0].legend(loc="ur", ncols=1)

    for disp_name, cmap_arg, _ in resolved:
        fig.colorbar(
            cmap_arg,
            loc="b",
            vmin=0.0,
            vmax=1.0,
            label=disp_name,
            ticks=[],
        )

    return fig, axs


def _normalize_pct_arg(val: float, name: str) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if 0.0 < fval < 1.0:
        fval *= 100.0
    return min(100.0, max(0.0, fval))


def show_colorspaces(
    luminance: float | None = None,
    *,
    saturation: float | None = None,
    hue: float | None = None,
    **kwargs: Any,
) -> tuple[Figure, AxesGrid]:
    """Visualize 2D cross-sections of HCL, HSL (HSLuv), and HPL (HPLuv) along ``luminance``, ``saturation``, or ``hue``.

    Parameters
    ----------
    luminance : float, optional
        Fixed perceptual luminance slice (percentage in ``[0, 100]`` or fraction in ``(0, 1)``;
        defaults to ``50.0`` when none of ``luminance``, ``saturation``, or ``hue`` is given).
    saturation : float, optional
        Fixed saturation slice (percentage in ``[0, 100]`` or fraction in ``(0, 1)``) plotting
        hue versus luminance.
    hue : float, optional
        Fixed hue angle in degrees ``[0, 360)`` plotting luminance versus saturation.
    **kwargs : Any
        Layout keyword arguments forwarded to :func:`~plotato.subplots` (such as
        ``refwidth``, ``ref_aspect``, and ``suptitle``).

    Returns
    -------
    tuple of (Figure, AxesGrid)
        Three-panel colorspace cross-section figure (HCL, HSLuv, HPLuv) and its axes grid.

    Examples
    --------
    >>> import plotato as plt
    >>> fig, axs = plt.show_colorspaces(luminance=65.0)
    >>> assert len(axs) == 3 and len(fig.to_svg()) > 0
    """
    provided = sum(v is not None for v in (luminance, saturation, hue))
    if provided > 1:
        raise ValueError("Specify at most one of luminance, saturation, or hue")
    if provided == 0:
        luminance = 50.0

    spaces = ("hcl", "hsl", "hpl")
    space_titles = {
        "hcl": "HCL",
        "hsl": "HSL",
        "hpl": "HPL",
    }
    refwidth = kwargs.pop("refwidth", 2.1)
    ref_aspect = kwargs.pop("ref_aspect", 1.0)

    if luminance is not None:
        lum_pct = _normalize_pct_arg(luminance, "luminance")
        suptitle = kwargs.pop(
            "suptitle", f"Hue-saturation cross-section for luminance {lum_pct:g}"
        )
        mode = "lum"
    elif saturation is not None:
        sat_pct = _normalize_pct_arg(saturation, "saturation")
        suptitle = kwargs.pop(
            "suptitle", f"Hue-luminance cross-section for saturation {sat_pct:g}"
        )
        mode = "sat"
    else:
        assert hue is not None
        hue_deg = float(hue) % 360.0
        suptitle = kwargs.pop(
            "suptitle", f"Luminance-saturation cross-section for hue {hue_deg:g}"
        )
        mode = "hue"

    fig, raw_axs = subplots(
        1,
        len(spaces),
        refwidth=refwidth,
        ref_aspect=ref_aspect,
        sharey=True,
        span=False,
        suptitle=suptitle,
        **kwargs,
    )
    axs = _ensure_grid(raw_axs)

    nx, ny = 96, 48

    for idx_s, (ax, space) in enumerate(zip(axs, spaces)):
        if mode == "lum":
            x_max, y_max = 360.0, 120.0
            xlabel = "hue"
            ylabel = "saturation"
            xticks = [0, 60, 120, 180, 240, 300, 360]
            yticks = [0, 20, 40, 60, 80, 100, 120]
        elif mode == "sat":
            x_max, y_max = 360.0, 100.0
            xlabel = "hue"
            ylabel = "luminance"
            xticks = [0, 60, 120, 180, 240, 300, 360]
            yticks = [0, 20, 40, 60, 80, 100]
        else:
            x_max, y_max = 100.0, 120.0
            xlabel = "luminance"
            ylabel = "saturation"
            xticks = [0, 20, 40, 60, 80, 100]
            yticks = [0, 20, 40, 60, 80, 100, 120]

        dx = x_max / float(nx)
        dy = y_max / float(ny)

        for ix in range(nx):
            xv = (ix + 0.5) * dx
            for iy in range(ny):
                yv = (iy + 0.5) * dy
                if mode == "lum":
                    h_val, s_val, l_val = xv, yv, lum_pct
                elif mode == "sat":
                    h_val, s_val, l_val = xv, sat_pct, yv
                else:
                    h_val, s_val, l_val = hue_deg, yv, xv

                if space == "hcl":
                    rgb = _hcl_to_srgb_clamped(h_val, s_val, l_val)
                elif space == "hsl":
                    if s_val > 100.0:
                        c_max = _hsluv.max_chroma_for_lh(l_val, h_val)
                        rgb = _hcl_to_srgb_clamped(
                            h_val, c_max * (s_val / 100.0), l_val
                        )
                    else:
                        rgb = _hsluv.hsluv_to_rgb((h_val, s_val, l_val))
                else:
                    if s_val > 100.0:
                        c_max = _hsluv.max_safe_chroma_for_l(l_val)
                        rgb = _hcl_to_srgb_clamped(
                            h_val, c_max * (s_val / 100.0), l_val
                        )
                    else:
                        rgb = _hsluv.hpluv_to_rgb((h_val, s_val, l_val))

                hex_col = to_hex(rgb)
                ax.add_rect(
                    (ix * dx, iy * dy),
                    dx + 0.02 * dx,
                    dy + 0.02 * dy,
                    facecolor=hex_col,
                    edgewidth=0.0,
                )

        ax.format(
            title=space_titles[space],
            xlim=(0.0, x_max),
            ylim=(0.0, y_max),
            xticks=xticks,
            yticks=yticks,
            xlabel=xlabel,
            ylabel=ylabel if idx_s == 0 else None,
            margin=0.0,
        )

    return fig, axs
