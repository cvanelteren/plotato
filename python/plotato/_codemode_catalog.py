"""Protocol constants, AST sandbox allowlists, exceptions, and topic catalog."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = (
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)


_VALID_OUTPUT_FORMATS: frozenset[str] = frozenset(
    {"png", "svg", "pdf", "html", "typst", "tiff", "json"}
)


_MAX_SPEC_BYTES: int = 20 * 1024 * 1024  # 20 MiB guard for external JSON specs


_MAX_CODE_BYTES: int = 256 * 1024  # 256 KiB guard for inline Python snippets


# Top-level constructors prioritized on bare symbol lookup (e.g. "subplots").
_BARE_TOP_LEVEL_PRIORITY: frozenset[str] = frozenset({"subplots", "figure", "facet"})


# Names forbidden as direct references or calls in restricted AST mode.
_BANNED_AST_NAMES: frozenset[str] = frozenset(
    {
        "__builtins__",
        "__cached__",
        "__file__",
        "__import__",
        "__loader__",
        "__spec__",
        "breakpoint",
        "compile",
        "copyright",
        "credits",
        "delattr",
        "dir",
        "eval",
        "exec",
        "exit",
        "getattr",
        "globals",
        "help",
        "input",
        "license",
        "locals",
        "memoryview",
        "object",
        "open",
        "quit",
        "setattr",
        "super",
        "type",
        "vars",
    }
)


# Frame / generator / coroutine introspection and file-I/O attributes blocked in restricted mode.
_BANNED_AST_ATTRS: frozenset[str] = frozenset(
    {
        "ag_code",
        "ag_frame",
        "cr_code",
        "cr_frame",
        "f_back",
        "f_builtins",
        "f_code",
        "f_globals",
        "f_locals",
        "fromfile",
        "func_code",
        "func_globals",
        "genfromtxt",
        "gi_code",
        "gi_frame",
        "load",
        "load_plotatorc",
        "load_ultraplotrc",
        "load_user_rc",
        "loadtxt",
        "memmap",
        "read_csv",
        "read_json",
        "read_parquet",
        "register_fonts",
        "save",
        "save_animation",
        "save_gif",
        "savefig",
        "savetxt",
        "savez",
        "savez_compressed",
        "tb_frame",
        "tb_next",
        "to_csv",
        "to_parquet",
        "tofile",
    }
)


class CodeModeExecError(RuntimeError):
    """Execution error raised by ``plotato_exec`` with captured worker diagnostics.

    Parameters
    ----------
    message : str
        Primary error message summarizing the failed code or spec execution.
    error_type : str, default 'RuntimeError'
        Original exception class name reported by the worker subprocess.
    stdout : str, default ''
        Captured standard output produced before the error occurred.
    stderr : str, default ''
        Captured standard error produced before the error occurred.
    traceback_text : str, default ''
        Formatted Python traceback string captured from the isolated worker.
    """

    def __init__(
        self,
        message: str,
        *,
        error_type: str = "RuntimeError",
        stdout: str = "",
        stderr: str = "",
        traceback_text: str = "",
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.codemode_stdout = stdout
        self.codemode_stderr = stderr
        self.codemode_traceback = traceback_text


class _UnknownToolError(Exception):
    """Internal sentinel for unknown MCP tool names (mapped to JSON-RPC -32602)."""


@dataclass
class _CachedFigure:
    spec_doc: dict[str, Any]
    layout_doc: dict[str, Any]
    render_dpi: float | None = None


# Curated topic catalog mapped to live Plotato symbols so signatures never drift.
_TOPIC_SPECS: dict[str, tuple[str, tuple[tuple[str, str], ...]]] = {
    "figure": (
        "Figure creation, layout, journal presets, and export",
        (
            ("plt.subplots", "top:subplots"),
            ("plt.figure", "top:figure"),
            ("plt.compose", "top:compose"),
            ("plt.spacer", "top:spacer"),
            ("plt.facet", "top:facet"),
            ("plt.FacetGrid", "top:FacetGrid"),
            ("plt.GridSpec", "top:GridSpec"),
            ("Figure.format", "Figure:format"),
            ("Figure.apply_journal", "Figure:apply_journal"),
            ("Figure.check", "Figure:check"),
            ("Figure.simulate_cvd", "Figure:simulate_cvd"),
            ("Figure.cvd_preview", "Figure:cvd_preview"),
            ("Figure.set_size_inches", "Figure:set_size_inches"),
            ("Figure.save", "Figure:save"),
            ("Figure.to_png", "Figure:to_png"),
            ("Figure.to_svg", "Figure:to_svg"),
            ("Figure.to_pdf", "Figure:to_pdf"),
            ("Figure.to_embed_html", "Figure:to_embed_html"),
            ("Figure.to_typst", "Figure:to_typst"),
            ("Figure.to_json", "Figure:to_json"),
            ("Figure.from_json", "Figure:from_json"),
            ("Figure.apply_patch", "Figure:apply_patch"),
            ("Figure.update_series", "Figure:update_series"),
            ("Figure.layout_json", "Figure:layout_json"),
            ("Figure.to_widget", "Figure:to_widget"),
            ("Figure.colorbar", "Figure:colorbar"),
            ("Figure.legend", "Figure:legend"),
        ),
    ),
    "axes": (
        "Core Axes configuration, twins, panels, insets, and annotations",
        (
            ("Axes.format", "Axes:format"),
            ("Axes.set_title", "Axes:set_title"),
            ("Axes.set_xlabel", "Axes:set_xlabel"),
            ("Axes.set_ylabel", "Axes:set_ylabel"),
            ("Axes.set_xlim", "Axes:set_xlim"),
            ("Axes.set_ylim", "Axes:set_ylim"),
            ("Axes.set_xscale", "Axes:set_xscale"),
            ("Axes.set_yscale", "Axes:set_yscale"),
            ("Axes.set_xticks", "Axes:set_xticks"),
            ("Axes.set_yticks", "Axes:set_yticks"),
            ("Axes.tick_params", "Axes:tick_params"),
            ("Axes.legend", "Axes:legend"),
            ("Axes.colorbar", "Axes:colorbar"),
            ("Axes.twinx", "Axes:twinx"),
            ("Axes.twiny", "Axes:twiny"),
            ("Axes.panel", "Axes:panel"),
            ("Axes.inset_axes", "Axes:inset_axes"),
            ("Axes.text", "Axes:text"),
            ("Axes.annotate", "Axes:annotate"),
            ("Axes.add_patch", "Axes:add_patch"),
            ("Axes.clear", "Axes:clear"),
        ),
    ),
    "1d": (
        "1D lines, scatters, bars, areas, stems, errorbars, and reference lines",
        (
            ("Axes.plot", "Axes:plot"),
            ("Axes.scatter", "Axes:scatter"),
            ("Axes.step", "Axes:step"),
            ("Axes.bar", "Axes:bar"),
            ("Axes.barh", "Axes:barh"),
            ("Axes.area", "Axes:area"),
            ("Axes.fill", "Axes:fill"),
            ("Axes.fill_between", "Axes:fill_between"),
            ("Axes.fill_betweenx", "Axes:fill_betweenx"),
            ("Axes.stackplot", "Axes:stackplot"),
            ("Axes.stairs", "Axes:stairs"),
            ("Axes.stem", "Axes:stem"),
            ("Axes.errorbar", "Axes:errorbar"),
            ("Axes.lollipop", "Axes:lollipop"),
            ("Axes.parametric", "Axes:parametric"),
            ("Axes.eventplot", "Axes:eventplot"),
            ("Axes.pie", "Axes:pie"),
            ("Axes.axhline", "Axes:axhline"),
            ("Axes.axvline", "Axes:axvline"),
            ("Axes.axhspan", "Axes:axhspan"),
            ("Axes.axvspan", "Axes:axvspan"),
            ("Axes.hlines", "Axes:hlines"),
            ("Axes.vlines", "Axes:vlines"),
        ),
    ),
    "2d": (
        "2D scalar fields, heatmaps, contours, vectors, and grids",
        (
            ("Axes.pcolormesh", "Axes:pcolormesh"),
            ("Axes.pcolor", "Axes:pcolor"),
            ("Axes.imshow", "Axes:imshow"),
            ("Axes.heatmap", "Axes:heatmap"),
            ("Axes.contour", "Axes:contour"),
            ("Axes.contourf", "Axes:contourf"),
            ("Axes.tricontour", "Axes:tricontour"),
            ("Axes.tricontourf", "Axes:tricontourf"),
            ("Axes.tripcolor", "Axes:tripcolor"),
            ("Axes.quiver", "Axes:quiver"),
            ("Axes.curved_quiver", "Axes:curved_quiver"),
            ("Axes.streamplot", "Axes:streamplot"),
            ("Axes.barbs", "Axes:barbs"),
            ("Axes.hexbin", "Axes:hexbin"),
            ("Axes.hist2d", "Axes:hist2d"),
            ("Axes.datashade", "Axes:datashade"),
        ),
    ),
    "stats": (
        "Distributions, categorical plots, statistical diagnostics, and flows",
        (
            ("Axes.hist", "Axes:hist"),
            ("Axes.kde", "Axes:kde"),
            ("Axes.ecdf", "Axes:ecdf"),
            ("Axes.boxplot", "Axes:boxplot"),
            ("Axes.violinplot", "Axes:violinplot"),
            ("Axes.raincloud", "Axes:raincloud"),
            ("Axes.ridgeline", "Axes:ridgeline"),
            ("Axes.beeswarm", "Axes:beeswarm"),
            ("Axes.volcano", "Axes:volcano"),
            ("Axes.forest", "Axes:forest"),
            ("Axes.qqplot", "Axes:qqplot"),
            ("Axes.bland_altman", "Axes:bland_altman"),
            ("Axes.treemap", "Axes:treemap"),
            ("Axes.sankey", "Axes:sankey"),
            ("Axes.chord", "Axes:chord"),
            ("Axes.parallel_coords", "Axes:parallel_coords"),
            ("Axes.radar", "Axes:radar"),
        ),
    ),
    "dynamical": (
        "Dynamical systems: equilibria, bifurcations, and phase trajectories",
        (
            ("Axes.fixed_points", "Axes:fixed_points"),
            ("Axes.bifurcation", "Axes:bifurcation"),
            ("Axes.trajectory", "Axes:trajectory"),
        ),
    ),
    "geo": (
        "Cartographic projections, rasters, choropleths, geoscience recipes, and vector overlays",
        (
            ("plt.Proj", "top:Proj"),
            ("plt.cf_plot", "top:cf_plot"),
            ("Axes.geo_raster", "Axes:geo_raster"),
            ("Axes.geo_vector", "Axes:geo_vector"),
            ("Axes.geo_mesh", "Axes:geo_mesh"),
            ("Axes.geo_scalebar", "Axes:geo_scalebar"),
            ("Axes.geo_stipple", "Axes:geo_stipple"),
            ("Axes.add_basemap", "Axes:add_basemap"),
            ("Axes.basemap", "Axes:basemap"),
            ("Axes.choropleth", "Axes:choropleth"),
            ("Axes.pressure_section", "Axes:pressure_section"),
            ("Axes.hovmoller", "Axes:hovmoller"),
            ("Axes.weather_front", "Axes:weather_front"),
            ("Axes.beachball", "Axes:beachball"),
            ("Axes.stratigraphic_column", "Axes:stratigraphic_column"),
            ("plt.available_geo_projections", "top:available_geo_projections"),
            ("plt.available_basemaps", "top:available_basemaps"),
            ("plt.builtin_countries", "top:builtin_countries"),
        ),
    ),
    "3d": (
        "3D surfaces, GPU volumetric layers, meshes, scatter, lines, bars, contours, and voxels",
        (
            ("Axes.mesh", "Axes:mesh"),
            ("Axes.points3d", "Axes:points3d"),
            ("Axes.volume", "Axes:volume"),
            ("Axes.isosurface", "Axes:isosurface"),
            ("Axes.image_cube", "Axes:image_cube"),
            ("Axes.plot3d", "Axes:plot3d"),
            ("Axes.line3d", "Axes:line3d"),
            ("Axes.scatter3d", "Axes:scatter3d"),
            ("Axes.plot_surface", "Axes:plot_surface"),
            ("Axes.mesh3d", "Axes:mesh3d"),
            ("Axes.bar3d", "Axes:bar3d"),
            ("Axes.quiver3d", "Axes:quiver3d"),
            ("Axes.contour3d", "Axes:contour3d"),
            ("Axes.voxels", "Axes:voxels"),
        ),
    ),
    "grammar": (
        "Declarative + Grammar of Graphics (ggplot, aes, geom_*) and CF-netCDF plotting",
        (
            ("plt.ggplot", "top:ggplot"),
            ("plt.aes", "top:aes"),
            ("plt.geom_point", "top:geom_point"),
            ("plt.geom_line", "top:geom_line"),
            ("plt.geom_bar", "top:geom_bar"),
            ("plt.geom_col", "top:geom_col"),
            ("plt.geom_area", "top:geom_area"),
            ("plt.geom_ribbon", "top:geom_ribbon"),
            ("plt.geom_histogram", "top:geom_histogram"),
            ("plt.geom_density", "top:geom_density"),
            ("plt.geom_boxplot", "top:geom_boxplot"),
            ("plt.geom_violin", "top:geom_violin"),
            ("plt.geom_smooth", "top:geom_smooth"),
            ("plt.geom_hline", "top:geom_hline"),
            ("plt.geom_vline", "top:geom_vline"),
            ("plt.cf_plot", "top:cf_plot"),
        ),
    ),
    "interactive": (
        "Reactive controls (sliders, toggles, dropdowns, custom plugins) and linked views",
        (
            ("Figure.add_slider", "Figure:add_slider"),
            ("Figure.add_toggle", "Figure:add_toggle"),
            ("Figure.add_dropdown", "Figure:add_dropdown"),
            ("Figure.add_custom_control", "Figure:add_custom_control"),
            ("Figure.link_axes", "Figure:link_axes"),
            ("Figure.link_cameras", "Figure:link_cameras"),
            ("Figure.on_control_change", "Figure:on_control_change"),
            ("Figure.set_control_dock", "Figure:set_control_dock"),
            ("plt.register_control", "top:register_control"),
        ),
    ),
    "extensibility": (
        "DisplayList primitives, PlotRecipe plugins, registries, and PlotatoError hierarchy",
        (
            ("plt.DisplayList", "top:DisplayList"),
            ("plt.PlotRecipe", "top:PlotRecipe"),
            ("Axes.add_recipe", "Axes:add_recipe"),
            ("Axes.add_display_list", "Axes:add_display_list"),
            ("plt.register_recipe", "top:register_recipe"),
            ("plt.register_colormap", "top:register_colormap"),
            ("plt.register_cmaps", "top:register_cmaps"),
            ("plt.register_colors", "top:register_colors"),
            ("plt.register_cycles", "top:register_cycles"),
            ("plt.register_fonts", "top:register_fonts"),
            ("plt.register_projection", "top:register_projection"),
            ("plt.register_scale", "top:register_scale"),
            ("plt.register_backend", "top:register_backend"),
            ("plt.register_control", "top:register_control"),
            ("plt.PlotatoError", "top:PlotatoError"),
            ("plt.PlotatoSpecError", "top:PlotatoSpecError"),
            ("plt.PlotatoLayoutError", "top:PlotatoLayoutError"),
            ("plt.PlotatoBackendError", "top:PlotatoBackendError"),
            ("plt.PlotatoDataError", "top:PlotatoDataError"),
            ("plt.PlotatoExportError", "top:PlotatoExportError"),
            ("plt.PlotatoPluginError", "top:PlotatoPluginError"),
        ),
    ),
    "formatting": (
        "Axes and figure formatting, ticks, spines, and rc settings",
        (
            ("Axes.format", "Axes:format"),
            ("Figure.format", "Figure:format"),
            ("Axes.tick_params", "Axes:tick_params"),
            ("Axes.set_xlabel", "Axes:set_xlabel"),
            ("Axes.set_ylabel", "Axes:set_ylabel"),
            ("Axes.set_title", "Axes:set_title"),
            ("Axes.set_xlim", "Axes:set_xlim"),
            ("Axes.set_ylim", "Axes:set_ylim"),
        ),
    ),
    "guides": (
        "Legends, colorbars, marginal panels, insets, and secondary axes",
        (
            ("Axes.legend", "Axes:legend"),
            ("Figure.legend", "Figure:legend"),
            ("Axes.colorbar", "Axes:colorbar"),
            ("Figure.colorbar", "Figure:colorbar"),
            ("Axes.panel", "Axes:panel"),
            ("Axes.panel_axes", "Axes:panel_axes"),
            ("Axes.inset_axes", "Axes:inset_axes"),
            ("Axes.secondary_xaxis", "Axes:secondary_xaxis"),
            ("Axes.secondary_yaxis", "Axes:secondary_yaxis"),
        ),
    ),
    "colormaps": (
        "Colormaps, color cycles, and normalization objects",
        (
            ("plt.available_colormaps", "top:available_colormaps"),
            ("plt.available_cycles", "top:available_cycles"),
            ("plt.Colormap", "top:Colormap"),
            ("plt.ContinuousColormap", "top:ContinuousColormap"),
            ("plt.DiscreteColormap", "top:DiscreteColormap"),
            ("plt.Cycle", "top:Cycle"),
            ("plt.Normalize", "top:Normalize"),
            ("plt.LogNorm", "top:LogNorm"),
            ("plt.TwoSlopeNorm", "top:TwoSlopeNorm"),
            ("plt.BoundaryNorm", "top:BoundaryNorm"),
        ),
    ),
    "themes": (
        "Built-in themes and publication journal presets",
        (
            ("plt.available_themes", "top:available_themes"),
            ("plt.available_journals", "top:available_journals"),
            ("Figure.apply_journal", "Figure:apply_journal"),
        ),
    ),
    "backends": (
        "Rendering backends and text modes (mathtext, typst, plain)",
        (
            ("plt.available_backends", "top:available_backends"),
            ("plt.list_backends", "top:list_backends"),
            ("Figure.to_png", "Figure:to_png"),
            ("Figure.to_svg", "Figure:to_svg"),
            ("Figure.to_pdf", "Figure:to_pdf"),
            ("Figure.to_embed_html", "Figure:to_embed_html"),
            ("Figure.to_typst", "Figure:to_typst"),
            ("plt.enable_quarto", "top:enable_quarto"),
            ("plt.quarto_embed", "top:quarto_embed"),
        ),
    ),
    "animation": (
        "Native Rust APNG, GIF, MP4, and interactive HTML5 frame-scrubber animations",
        (
            ("plt.Animation", "top:Animation"),
            ("plt.FuncAnimation", "top:FuncAnimation"),
            ("plt.ArtistAnimation", "top:ArtistAnimation"),
            ("plt.animation_runtime_js", "top:animation_runtime_js"),
            ("plt.animation_script_tag", "top:animation_script_tag"),
            ("plt.save_animation", "top:save_animation"),
            ("plt.save_gif", "top:save_gif"),
        ),
    ),
    "accessibility": (
        "Color Vision Deficiency (CVD) simulation, WCAG contrast, and publication linting",
        (
            ("Figure.check", "Figure:check"),
            ("Figure.simulate_cvd", "Figure:simulate_cvd"),
            ("Figure.cvd_preview", "Figure:cvd_preview"),
            ("plt.simulate_cvd", "top:simulate_cvd"),
            ("plt.wcag_contrast", "top:wcag_contrast"),
            ("plt.check_palette", "top:check_palette"),
        ),
    ),
}


_SPECIAL_TOPICS: dict[str, str] = {
    "bio": "Biosciences & clinical plotting helpers (plotato.bio)",
    "chem": "Chemistry & spectroscopy helpers (plotato.chem)",
    "sci_proj": "Scientific projections: stereonet, Smith, Skew-T, IPF (plotato.sci_proj)",
    "rc": "Global style and runtime configuration keys (plt.rc)",
    "spec": "Declarative Rust FigureSpec JSON field inventory and minimal example",
}
