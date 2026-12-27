"""Idiomatic, type-accurate C99 usage examples for Plotato's C ABI reference."""

from __future__ import annotations

# Explicit idiomatic C99 examples for non-trivial, struct-based, or standalone C ABI functions.
_EXPLICIT_C_EXAMPLES: dict[str, str] = {
    "plotato_set_theme": """#include "plotato.h"

int main(void) {
    double x[4] = {0.0, 1.5, 3.0, 4.5};
    double y[4] = {1.2, 2.8, 2.1, 3.9};
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 4.0, 150.0);
    plotato_set_theme(fig, "nature");
    plotato_add_line(fig, 0, x, y, 4, "response", "#2563eb", 1.6);
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_figure_set_suptitle": """#include "plotato.h"

int main(void) {
    double x[4] = {0.0, 1.0, 2.0, 3.0};
    double y[4] = {0.5, 1.8, 1.4, 2.9};
    PlotatoFigure *fig = plotato_figure_new(1, 2, 7.5, 3.5, 150.0);
    plotato_add_line(fig, 0, x, y, 4, "panel A", "#2563eb", 1.5);
    plotato_add_line(fig, 1, x, y, 4, "panel B", "#dc2626", 1.5);
    plotato_figure_set_suptitle(fig, "Experimental Overview");
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_figure_set_spacing": """#include "plotato.h"

int main(void) {
    PlotatoFigure *fig = plotato_figure_new(2, 2, 7.0, 5.5, 150.0);
    plotato_figure_set_spacing(fig, 18.0, 14.0);
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_set_axes_limits": """#include "plotato.h"

int main(void) {
    double x[4] = {0.0, 2.0, 4.0, 6.0};
    double y[4] = {0.4, 1.7, 1.1, 2.5};
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 4.0, 150.0);
    plotato_add_line(fig, 0, x, y, 4, "signal", "#0284c7", 1.6);
    plotato_set_axes_limits(fig, 0, -0.5, 6.5, 0.0, 3.0);
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_set_axes_spine_bounds": """#include "plotato.h"

int main(void) {
    double x[4] = {1.0, 2.5, 4.0, 5.5};
    double y[4] = {0.8, 2.1, 1.6, 3.2};
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 4.0, 150.0);
    plotato_add_scatter(fig, 0, x, y, 4, 28.0, "samples", "#0f766e");
    plotato_set_axes_spine_bounds(fig, 0, 1.0, 5.5, 0.8, 3.2);
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_set_axes_inbounds": """#include "plotato.h"

int main(void) {
    double x[4] = {0.0, 1.5, 3.0, 4.5};
    double y[4] = {1.0, 2.4, 1.9, 3.6};
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 4.0, 150.0);
    plotato_add_line(fig, 0, x, y, 4, "trace", "#2563eb", 1.5);
    plotato_set_axes_inbounds(fig, 0, 1);
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_register_font_file": """#include "plotato.h"
#include <stdio.h>

int main(void) {
    if (plotato_register_font_file("fonts/Inter-Regular.ttf") != 0) {
        fprintf(stderr, "Font load warning: %s\\n", plotato_last_error());
    }
    return 0;
}""",
    "plotato_register_font_dir": """#include "plotato.h"
#include <stdio.h>

int main(void) {
    if (plotato_register_font_dir("assets/fonts") != 0) {
        fprintf(stderr, "Font dir warning: %s\\n", plotato_last_error());
    }
    return 0;
}""",
    "plotato_set_axes_scale": """#include "plotato.h"

int main(void) {
    double x[4] = {1.0, 10.0, 100.0, 1000.0};
    double y[4] = {0.02, 0.18, 1.45, 9.80};
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 4.0, 150.0);
    plotato_add_line(fig, 0, x, y, 4, "spectrum", "#7c3aed", 1.6);
    plotato_set_axes_scale(fig, 0, "log", "log");
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_set_axes_grid": """#include "plotato.h"

int main(void) {
    double x[4] = {0.0, 2.0, 4.0, 6.0};
    double y[4] = {1.1, 2.6, 1.9, 3.4};
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 4.0, 150.0);
    plotato_add_line(fig, 0, x, y, 4, "series", "#2563eb", 1.5);
    plotato_set_axes_grid(fig, 0, 1);
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_set_axes_date_format": """#include "plotato.h"

int main(void) {
    double ts[4] = {1704067200.0, 1706745600.0, 1709251200.0, 1711929600.0};
    double val[4] = {14.2, 16.8, 19.4, 22.1};
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 4.0, 150.0);
    plotato_add_line(fig, 0, ts, val, 4, "monthly", "#0284c7", 1.6);
    plotato_set_axes_date_format(fig, 0, 0, "%Y-%m", 0);
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_add_line_styled": """#include "plotato.h"

int main(void) {
    double x[5] = {0.0, 1.0, 2.0, 3.0, 4.0};
    double y[5] = {0.5, 1.9, 1.4, 2.8, 3.3};
    PlotatoLineOpts opts = { "dashed", "o", 0.9, NULL };
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 4.0, 150.0);
    plotato_add_line_styled(fig, 0, x, y, 5, "model", "#2563eb", 1.8, &opts);
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_add_scatter_styled": """#include "plotato.h"

int main(void) {
    double x[4] = {0.5, 1.8, 3.1, 4.4};
    double y[4] = {1.2, 2.7, 2.0, 3.8};
    double c[4] = {0.2, 0.5, 0.8, 1.0};
    PlotatoScatterOpts opts = { "o", 0.85, c, "Viridis" };
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 4.0, 150.0);
    plotato_add_scatter_styled(fig, 0, x, y, 4, 36.0, "obs", NULL, &opts);
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_add_bar_styled": """#include "plotato.h"

int main(void) {
    double x[4] = {0.0, 1.0, 2.0, 3.0};
    double h[4] = {3.4, 5.1, 4.2, 6.0};
    const char *cats[4] = { "Ctrl", "Low", "Mid", "High" };
    PlotatoBarOpts opts = { 0, NULL, "/", cats };
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 4.0, 150.0);
    plotato_add_bar_styled(fig, 0, x, h, 4, 0.65, "yield", "#0f766e", &opts);
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_add_heatmap_styled": """#include "plotato.h"

int main(void) {
    double z[6] = {0.2, 0.8, 1.4, 0.5, 1.1, 1.9};
    PlotatoHeatmapOpts opts = { 0.0, 2.0, 1, {0.0, 3.0, 0.0, 2.0}, 1, "bilinear" };
    PlotatoFigure *fig = plotato_figure_new(1, 1, 5.5, 4.0, 150.0);
    plotato_add_heatmap_styled(fig, 0, z, 2, 3, "Magma", &opts);
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_add_hist": """#include "plotato.h"

int main(void) {
    double vals[8] = {1.1, 1.4, 1.8, 2.0, 2.2, 2.5, 2.9, 3.4};
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 4.0, 150.0);
    plotato_add_hist(fig, 0, vals, 8, 5, 1, "samples", "#2563eb");
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_add_errorbar": """#include "plotato.h"

int main(void) {
    double x[4] = {1.0, 2.0, 3.0, 4.0};
    double y[4] = {2.4, 3.8, 3.1, 4.6};
    double yerr[4] = {0.25, 0.35, 0.20, 0.40};
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 4.0, 150.0);
    plotato_add_errorbar(fig, 0, x, y, yerr, 4, "mean +/- sd", "#0284c7", 1.5);
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_add_fill_between": """#include "plotato.h"

int main(void) {
    double x[4] = {0.0, 1.5, 3.0, 4.5};
    double lo[4] = {0.8, 1.5, 1.2, 2.1};
    double hi[4] = {1.4, 2.4, 2.1, 3.2};
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 4.0, 150.0);
    plotato_add_fill_between(fig, 0, x, lo, hi, 4, "95% CI", "#38bdf8", 0.35);
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_add_contour": """#include "plotato.h"

int main(void) {
    double x[3] = {-1.0, 0.0, 1.0};
    double y[3] = {-1.0, 0.0, 1.0};
    double z[9] = {0.2, 0.6, 0.2, 0.6, 1.0, 0.6, 0.2, 0.6, 0.2};
    double levels[4] = {0.2, 0.4, 0.6, 0.8};
    PlotatoFigure *fig = plotato_figure_new(1, 1, 5.5, 4.5, 150.0);
    plotato_add_contour(fig, 0, x, y, z, 3, 3, levels, 4, 1, "both", "Viridis", 0.95);
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_add_annotation": """#include "plotato.h"

int main(void) {
    double x[4] = {0.0, 1.5, 3.0, 4.5};
    double y[4] = {0.8, 2.9, 1.7, 2.2};
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 4.0, 150.0);
    plotato_add_line(fig, 0, x, y, 4, "signal", "#2563eb", 1.6);
    plotato_add_annotation(fig, 0, "Peak", 1.5, 2.9, 10.0, "#dc2626");
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_add_series_colorbar": """#include "plotato.h"

int main(void) {
    double z[4] = {0.1, 0.4, 0.7, 1.0};
    PlotatoFigure *fig = plotato_figure_new(1, 1, 5.5, 4.0, 150.0);
    plotato_add_heatmap(fig, 0, z, 2, 2, "Viridis");
    plotato_add_series_colorbar(fig, 0, 0, "r", "Intensity");
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_set_ternary": """#include "plotato.h"

int main(void) {
    double t[3] = {50.0, 25.0, 30.0};
    double l[3] = {25.0, 55.0, 20.0};
    double r[3] = {25.0, 20.0, 50.0};
    PlotatoFigure *fig = plotato_figure_new(1, 1, 4.8, 4.5, 150.0);
    plotato_set_ternary(fig, 0, 100.0, 5, "A (%)", "B (%)", "C (%)");
    plotato_add_ternary_scatter(fig, 0, t, l, r, 3, "#e11d48", 32.0);
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_add_ternary_scatter": """#include "plotato.h"

int main(void) {
    double t[3] = {60.0, 20.0, 35.0};
    double l[3] = {20.0, 50.0, 25.0};
    double r[3] = {20.0, 30.0, 40.0};
    PlotatoFigure *fig = plotato_figure_new(1, 1, 4.8, 4.5, 150.0);
    plotato_set_ternary(fig, 0, 100.0, 5, "Fe", "Cr", "Ni");
    plotato_add_ternary_scatter(fig, 0, t, l, r, 3, "#2563eb", 30.0);
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_add_card": """#include "plotato.h"

int main(void) {
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 4.0, 150.0);
    plotato_add_card(fig, 0, 0.05, 0.65, 0.38, 0.28, "R^2 = 0.994", "RMSE = 0.042", "#2563eb");
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_format_chem_formula": """#include "plotato.h"
#include <stdio.h>

int main(void) {
    PlotatoBuffer formatted = plotato_format_chem_formula("Fe2(SO4)3^2+");
    if (formatted.ptr != NULL) {
        printf("%s\\n", (const char *)formatted.ptr);
        plotato_free_buffer(formatted);
    }
    return 0;
}""",
    "plotato_geo_projection_names": """#include "plotato.h"
#include <stdio.h>

int main(void) {
    PlotatoBuffer names = plotato_geo_projection_names();
    if (names.ptr != NULL) {
        printf("%s\\n", (const char *)names.ptr);
        plotato_free_buffer(names);
    }
    return 0;
}""",
    "plotato_set_axes_geo": """#include "plotato.h"

int main(void) {
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.4, 3.8, 150.0);
    plotato_set_axes_geo(fig, 0, "robinson", 0.0, 0.0);
    plotato_set_basemap(fig, 0, "physical");
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_welch_ttest_pvalue": """#include "plotato.h"
#include <stdio.h>

int main(void) {
    double ctrl[4] = {4.8, 5.1, 4.9, 5.3};
    double drug[4] = {6.4, 6.9, 6.6, 7.1};
    double p = plotato_welch_ttest_pvalue(ctrl, 4, drug, 4);
    printf("Welch p = %.4g\\n", p);
    return 0;
}""",
    "plotato_mann_whitney_u_pvalue": """#include "plotato.h"
#include <stdio.h>

int main(void) {
    double ctrl[4] = {4.8, 5.1, 4.9, 5.3};
    double drug[4] = {6.4, 6.9, 6.6, 7.1};
    double p = plotato_mann_whitney_u_pvalue(ctrl, 4, drug, 4);
    printf("Mann-Whitney U p = %.4g\\n", p);
    return 0;
}""",
    "plotato_hierarchical_cluster_order": """#include "plotato.h"
#include <stdio.h>

int main(void) {
    double data[6] = {0.1, 0.2, 0.9, 0.8, 0.15, 0.25};
    size_t order[3] = {0, 0, 0};
    if (plotato_hierarchical_cluster_order(data, 3, 2, "euclidean", "ward", order) == 0) {
        printf("Leaf order: %zu, %zu, %zu\\n", order[0], order[1], order[2]);
    }
    return 0;
}""",
    "plotato_compose_h": """#include "plotato.h"

int main(void) {
    PlotatoFigure *left = plotato_figure_new(1, 1, 3.5, 3.0, 150.0);
    PlotatoFigure *right = plotato_figure_new(1, 1, 3.5, 3.0, 150.0);
    const PlotatoFigure *figs[2] = { left, right };
    double ratios[2] = { 1.0, 1.5 };
    PlotatoFigure *combined = plotato_compose_h(figs, 2, ratios);
    PlotatoBuffer svg = plotato_render_svg(combined);
    plotato_free_buffer(svg);
    plotato_figure_free(combined);
    plotato_figure_free(left);
    plotato_figure_free(right);
    return 0;
}""",
    "plotato_compose_v": """#include "plotato.h"

int main(void) {
    PlotatoFigure *top = plotato_figure_new(1, 1, 5.0, 2.5, 150.0);
    PlotatoFigure *bot = plotato_figure_new(1, 1, 5.0, 2.5, 150.0);
    const PlotatoFigure *figs[2] = { top, bot };
    double ratios[2] = { 1.2, 1.0 };
    PlotatoFigure *combined = plotato_compose_v(figs, 2, ratios);
    PlotatoBuffer svg = plotato_render_svg(combined);
    plotato_free_buffer(svg);
    plotato_figure_free(combined);
    plotato_figure_free(top);
    plotato_figure_free(bot);
    return 0;
}""",
    "plotato_compose_grid": """#include "plotato.h"

int main(void) {
    PlotatoFigure *a = plotato_figure_new(1, 1, 3.0, 2.5, 150.0);
    PlotatoFigure *b = plotato_figure_new(1, 1, 3.0, 2.5, 150.0);
    const PlotatoFigure *figs[2] = { a, b };
    PlotatoFigure *grid = plotato_compose_grid(figs, 1, 2, NULL, NULL, "a", "Composed Panels", NULL);
    PlotatoBuffer svg = plotato_render_svg(grid);
    plotato_free_buffer(svg);
    plotato_figure_free(grid);
    plotato_figure_free(a);
    plotato_figure_free(b);
    return 0;
}""",
    "plotato_figure_axes_at_cell": """#include "plotato.h"
#include <stdio.h>

int main(void) {
    PlotatoFigure *fig = plotato_figure_new(2, 2, 6.0, 5.0, 150.0);
    int32_t ax_id = plotato_figure_axes_at_cell(fig, 1, 0);
    printf("Bottom-left axes ID: %d\\n", ax_id);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_render_png_cpu": """#include "plotato.h"

int main(void) {
    double x[4] = {0.0, 1.5, 3.0, 4.5};
    double y[4] = {0.5, 1.8, 1.4, 2.6};
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 4.0, 150.0);
    plotato_add_line(fig, 0, x, y, 4, "signal", "#2563eb", 1.5);
    PlotatoBuffer png = plotato_render_png_cpu(fig, 150.0);
    plotato_free_buffer(png);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_render_tiff": """#include "plotato.h"

int main(void) {
    double x[4] = {0.0, 1.5, 3.0, 4.5};
    double y[4] = {0.5, 1.8, 1.4, 2.6};
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 4.0, 300.0);
    plotato_add_line(fig, 0, x, y, 4, "signal", "#2563eb", 1.5);
    PlotatoBuffer tiff = plotato_render_tiff(fig, 300.0, "lzw", false);
    plotato_free_buffer(tiff);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_render_tiff_cpu": """#include "plotato.h"

int main(void) {
    double x[4] = {0.0, 1.5, 3.0, 4.5};
    double y[4] = {0.5, 1.8, 1.4, 2.6};
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 4.0, 300.0);
    plotato_add_line(fig, 0, x, y, 4, "signal", "#2563eb", 1.5);
    PlotatoBuffer tiff = plotato_render_tiff_cpu(fig, 300.0, "lzw", false);
    plotato_free_buffer(tiff);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_add_stream_line": """#include "plotato.h"

int main(void) {
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 3.5, 150.0);
    uint64_t sid = plotato_add_stream_line(fig, 0, 1024, 60.0, "sensor", "#0284c7", 1.5, "lttb", 256);
    plotato_stream_push(fig, sid, 0.0, 1.2);
    plotato_stream_push(fig, sid, 1.0, 1.8);
    plotato_stream_sync(fig, 256);
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_stream_push": """#include "plotato.h"

int main(void) {
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 3.5, 150.0);
    uint64_t sid = plotato_add_stream_line(fig, 0, 1024, 60.0, "voltage", "#2563eb", 1.5, "lttb", 256);
    plotato_stream_push(fig, sid, 0.0, 3.25);
    plotato_stream_push(fig, sid, 0.5, 3.31);
    plotato_stream_sync(fig, 256);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_stream_push_batch": """#include "plotato.h"

int main(void) {
    double xs[4] = {0.0, 0.5, 1.0, 1.5};
    double ys[4] = {1.1, 1.6, 1.4, 2.0};
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 3.5, 150.0);
    uint64_t sid = plotato_add_stream_line(fig, 0, 1024, 60.0, "batch", "#0f766e", 1.5, "lttb", 256);
    plotato_stream_push_batch(fig, sid, xs, ys, 4);
    plotato_stream_sync(fig, 256);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_stream_clear": """#include "plotato.h"

int main(void) {
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 3.5, 150.0);
    uint64_t sid = plotato_add_stream_line(fig, 0, 512, 30.0, "channel", "#2563eb", 1.5, "lttb", 128);
    plotato_stream_push(fig, sid, 0.0, 0.8);
    plotato_stream_clear(fig, sid);
    plotato_stream_sync(fig, 128);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_stream_sync": """#include "plotato.h"

int main(void) {
    double xs[3] = {0.0, 1.0, 2.0};
    double ys[3] = {0.5, 1.4, 1.1};
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 3.5, 150.0);
    uint64_t sid = plotato_add_stream_line(fig, 0, 512, 30.0, "stream", "#2563eb", 1.5, "lttb", 128);
    plotato_stream_push_batch(fig, sid, xs, ys, 3);
    plotato_stream_sync(fig, 128);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_stream_frame_delta_json": """#include "plotato.h"

int main(void) {
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 3.5, 150.0);
    uint64_t sid = plotato_add_stream_line(fig, 0, 512, 30.0, "stream", "#2563eb", 1.5, "lttb", 128);
    plotato_stream_push(fig, sid, 0.0, 1.2);
    PlotatoBuffer delta = plotato_stream_frame_delta_json(fig, 128);
    plotato_free_buffer(delta);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_grammar_build_figure": """#include "plotato.h"

int main(void) {
    double xs[4] = {1.0, 2.0, 3.0, 4.0};
    double ys[4] = {1.4, 2.8, 2.3, 3.9};
    PlotatoGrammarColumn cols[2] = {
        { "x", 0, 4, xs, NULL, NULL, NULL, NULL },
        { "y", 0, 4, ys, NULL, NULL, NULL, NULL }
    };
    const char *spec = "{\\"layers\\":[{\\"mark\\":\\"line\\",\\"aes\\":{\\"x\\":\\"x\\",\\"y\\":\\"y\\"}}]}";
    PlotatoFigure *fig = plotato_grammar_build_figure(spec, cols, 2);
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_render_grammar_spec": """#include "plotato.h"

int main(void) {
    double xs[4] = {1.0, 2.0, 3.0, 4.0};
    double ys[4] = {1.4, 2.8, 2.3, 3.9};
    PlotatoGrammarColumn cols[2] = {
        { "x", 0, 4, xs, NULL, NULL, NULL, NULL },
        { "y", 0, 4, ys, NULL, NULL, NULL, NULL }
    };
    const char *spec = "{\\"layers\\":[{\\"mark\\":\\"point\\",\\"aes\\":{\\"x\\":\\"x\\",\\"y\\":\\"y\\"}}]}";
    PlotatoBuffer svg = plotato_render_grammar_spec(spec, cols, 2, "svg", 150.0);
    plotato_free_buffer(svg);
    return 0;
}""",
    "plotato_get_interactive_json": """#include "plotato.h"

int main(void) {
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 4.0, 150.0);
    plotato_add_toggle(fig, "grid", "Show Grid", 1, "[]");
    PlotatoBuffer inter = plotato_get_interactive_json(fig);
    plotato_free_buffer(inter);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_set_interactive_json": """#include "plotato.h"

int main(void) {
    PlotatoFigure *fig = plotato_figure_new(1, 1, 6.0, 4.0, 150.0);
    plotato_set_interactive_json(fig, "{\\"controls\\":[],\\"brushes\\":[]}");
    PlotatoBuffer html = plotato_render_embed_html(fig);
    plotato_free_buffer(html);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_configure_broken_axes": """#include "plotato.h"

int main(void) {
    uint32_t ax_ids[2] = {0, 1};
    double seg_lo[2] = {0.0, 95.0};
    double seg_hi[2] = {5.0, 100.0};
    PlotatoFigure *fig = plotato_figure_new(1, 2, 6.4, 3.6, 150.0);
    plotato_configure_broken_axes(fig, ax_ids, seg_lo, seg_hi, 2, 0, 0.015, 1);
    PlotatoBuffer svg = plotato_render_svg(fig);
    plotato_free_buffer(svg);
    plotato_figure_free(fig);
    return 0;
}""",
    "plotato_apply_journal_preset": """#include "plotato.h"

int main(void) {
    double x[4] = {0.0, 1.5, 3.0, 4.5};
    double y[4] = {0.6, 1.9, 1.5, 2.7};
    PlotatoFigure *fig = plotato_figure_new(1, 1, 0.0, 0.0, 300.0);
    plotato_apply_journal_preset(fig, "nature", 1.0, 0.75);
    plotato_add_line(fig, 0, x, y, 4, "signal", "#2563eb", 1.2);
    PlotatoBuffer pdf = plotato_render_pdf(fig);
    plotato_free_buffer(pdf);
    plotato_figure_free(fig);
    return 0;
}""",
}


def _default_c_str(pname: str, fn_name: str) -> str:
    low = pname.lower()
    if "json" in low:
        if "options" in low:
            return '"[\\"A\\",\\"B\\"]"'
        if "bindings" in low:
            return '"[]"'
        if "track" in low:
            return '"{\\"id\\":\\"t\\",\\"frames\\":[]}"'
        if "spec" in low:
            if "energy" in fn_name:
                return '"{\\"pathways\\":[{\\"states\\":[{\\"label\\":\\"SM\\",\\"energy\\":0.0},{\\"label\\":\\"P\\",\\"energy\\":-8.5}]}]}"'
            if "gene_track" in fn_name:
                return '"{\\"exons\\":[[100,260],[420,610]],\\"strand\\":\\"+\\"}"'
            if "swimmer" in fn_name:
                return '"{\\"patients\\":[{\\"id\\":\\"P1\\",\\"duration\\":14.0},{\\"id\\":\\"P2\\",\\"duration\\":9.5}]}"'
            if "oncoprint" in fn_name:
                return '"{\\"genes\\":[\\"TP53\\",\\"KRAS\\"],\\"samples\\":[\\"S1\\",\\"S2\\"],\\"alterations\\":[[\\"missense\\",\\"\\"],[\\"\\",\\"amp\\"]]}"'
            if "circos" in fn_name:
                return '"{\\"sectors\\":[[\\"chr1\\",100.0],[\\"chr2\\",80.0]]}"'
            return '"{}"'
        return '"{}"'
    if "newick" in low:
        return '"((A:0.2,B:0.3):0.15,(C:0.25,D:0.18):0.2);"'
    if "cmap" in low:
        return '"Viridis"'
    if "color" in low:
        return '"#2563eb"'
    if "kind" in low:
        return '"schmidt"'
    if "alphabet" in low:
        return '"dna"'
    if "layout" in low:
        return '"rectangular"'
    if "metric" in low:
        return '"euclidean"'
    if "method" in low:
        return '"ward"'
    if "orientation" in low:
        return '"top"'
    if "sort_by" in low:
        return '"cardinality"'
    if "agg" in low:
        return '"count"'
    if "how" in low:
        return '"log"'
    if "default_mode" in low:
        return '"box"'
    if "plot_mode" in low:
        return '"density"'
    if "selected" in low:
        return '"A"'
    if "name" in low and "molecule" in fn_name:
        return '"caffeine"'
    if "alpha_name" in low:
        return '"alpha"'
    if "beta_name" in low:
        return '"beta"'
    if "label_a" in low:
        return '"A"'
    if "label_b" in low:
        return '"B"'
    if "label_c" in low:
        return '"C"'
    if "label_d" in low:
        return '"D"'
    if "id" == low:
        return '"ctrl_0"'
    return f'"{pname}"'


def _default_c_scalar(pname: str, ptype: str, fn_name: str) -> str:
    low = pname.lower()
    if ptype == "bool":
        return "false"
    if ptype in ("uint32_t", "size_t", "int32_t", "uint64_t"):
        if low in ("ax_idx", "axes_id", "ax_bars"):
            return "0"
        if low == "ax_matrix":
            return "1"
        if low == "ax_set_sizes":
            return "2"
        if low in (
            "n_groups",
            "n_categories",
            "n_hues",
            "n_sets",
            "n_series",
            "n_axes",
            "n_colors",
        ):
            return "2"
        if low in ("n_rows", "n_cols", "n_cols", "n_positions", "n_times", "n_gate"):
            return "3"
        if low in ("nx", "ny"):
            return "64" if "datashade" in fn_name else "2"
        if low in (
            "n",
            "len",
            "n_items",
            "n_query",
            "n_ref",
            "n_top",
            "n_bottom",
            "n_edges",
            "n_obstacles",
            "n_genes",
        ):
            return "4" if "upset" in fn_name else "3"
        if low == "n_rings":
            return "4"
        if low in ("tiling_p",):
            return "7"
        if low in ("tiling_q",):
            return "3"
        if low in ("max_iter",):
            return "120"
        if low in ("max_intersections",):
            return "10"
        if low in ("min_count", "spread_px", "sample_size", "top_n_labels"):
            return "1" if low != "sample_size" else "20"
        return "1"
    # double defaults
    if "alpha" in low:
        return "0.85"
    if "linewidth" in low or "width" in low:
        return "1.5"
    if "size" in low or "pad" in low:
        return "18.0" if "marker" in low else "8.0"
    if "z0" == low:
        return "50.0"
    if "p_top" == low:
        return "100.0"
    if "p_bottom" == low:
        return "1050.0"
    if "tmin" == low:
        return "-40.0"
    if "tmax" == low:
        return "40.0"
    if "azim" in low:
        return "35.0"
    if "elev" in low:
        return "22.0"
    if "vmin" == low:
        return "0.0"
    if "vmax" == low:
        return "1.0"
    if "genome_wide_p" == low:
        return "5e-8"
    if "suggestive_p" == low:
        return "1e-5"
    if "pvalue" == low or "p_thresh" == low:
        return "0.01"
    if "ci_level" == low:
        return "0.95"
    if "loa_sd" == low:
        return "1.96"
    if "gap_deg" == low:
        return "4.0"
    if "grid_spacing" in low:
        return "15.0"
    if "half_angle" in low:
        return "25.0"
    if "trend" in low:
        return "60.0"
    if "plunge" in low:
        return "35.0"
    if "pd_threshold" == low:
        return "20.0"
    if "pr_threshold" == low:
        return "-30.0"
    if "temperature" == low:
        return "365.0"
    if "x_alpha" == low:
        return "0.20"
    if "x_beta" == low:
        return "0.80"
    if "x0" == low:
        return "0.45"
    if "play_fps" == low:
        return "24.0"
    if "step" == low:
        return "0.5"
    if "max" == low:
        return "10.0"
    if "min" == low:
        return "0.0"
    if "value" == low:
        return "2.5"
    if "fc_thresh" == low:
        return "1.0"
    if "mz_tolerance" == low:
        return "0.05"
    if "overlap" == low:
        return "0.5"
    if "bandwidth" == low:
        return "0.35"
    if "density" == low:
        return "1.0"
    if "null_value" == low:
        return "0.0"
    return "1.0"


_CURATED_IN_JSON: frozenset[str] = frozenset(
    {
        "plotato_last_error",
        "plotato_figure_new",
        "plotato_figure_from_json",
        "plotato_figure_to_json",
        "plotato_figure_apply_patch",
        "plotato_figure_free",
        "plotato_add_line",
        "plotato_add_scatter",
        "plotato_add_bar",
        "plotato_add_heatmap",
        "plotato_format_axes",
        "plotato_add_legend",
        "plotato_add_colorbar",
        "plotato_add_fixed_points",
        "plotato_add_bifurcation",
        "plotato_add_trajectory",
        "plotato_set_basemap",
        "plotato_add_country_choropleth",
        "plotato_add_geojson_choropleth",
        "plotato_add_great_circle",
        "plotato_add_tissot",
        "plotato_add_north_arrow",
        "plotato_add_geo_scalebar",
        "plotato_add_geo_raster",
        "plotato_render_svg",
        "plotato_render_png",
        "plotato_render_pdf",
        "plotato_render_html",
        "plotato_render_embed_html",
        "plotato_free_buffer",
        "plotato_figure_check_json",
        "plotato_string_free",
        "plotato_figure_to_cvd_png",
        "plotato_bytes_free",
        "plotato_simulate_cvd_rgb",
        "plotato_add_layer",
    }
)


def build_c_abi_example(name: str, ret: str, params: list[dict[str, str]]) -> str:
    """Synthesize a self-contained, type-accurate C99 usage example matching ``include/plotato.h``."""
    if name in _CURATED_IN_JSON:
        return ""
    if name in _EXPLICIT_C_EXAMPLES:
        return _EXPLICIT_C_EXAMPLES[name]

    decls: list[str] = []
    call_args: list[str] = []
    needs_fig = any(p["name"] == "fig" for p in params)
    n_axes_fig = (
        3
        if name == "plotato_add_upset"
        else (2 if "link_" in name or "brush" in name else 1)
    )

    for p in params:
        pname = p["name"]
        # Normalize pointer spacing cleanly
        ptype_clean = " ".join(p["type"].split())

        if pname == "fig" and "PlotatoFigure" in ptype_clean:
            call_args.append("fig")
            continue

        if (
            "const char *const *" in ptype_clean
            or "const char * const *" in ptype_clean
        ):
            var = pname
            if pname in (
                "group_labels",
                "category_labels",
                "hue_labels",
                "set_names",
                "group_names",
                "series_labels",
                "axes_labels",
                "colors",
            ):
                vals = '"#2563eb", "#dc2626"' if "color" in pname else '"A", "B"'
                decls.append(f"    const char *{var}[2] = {{{vals}}};")
            elif pname == "chroms" or pname.startswith("chroms_"):
                decls.append(f'    const char *{var}[3] = {{"1", "2", "3"}};')
            else:
                decls.append(
                    f'    const char *{var}[3] = {{"item1", "item2", "item3"}};'
                )
            call_args.append(var)
        elif ptype_clean == "const char *":
            call_args.append(_default_c_str(pname, name))
        elif ptype_clean == "const double *":
            var = pname
            if pname in ("group_values", "cell_values"):
                decls.append(f"    double {var}[6] = {{1.2, 1.6, 1.9, 2.4, 2.8, 3.1}};")
            elif pname in (
                "matrix",
                "rows_flat",
                "series_flat",
                "data",
                "pwm",
                "edges_xy",
                "dirs_xyz",
                "pct_expressed",
                "mean_expr",
            ):
                decls.append(
                    f"    double {var}[12] = {{0.2, 0.5, 0.3, 0.4, 0.6, 0.2, 0.3, 0.7, 0.5, 0.4, 0.2, 0.6}};"
                )
            elif pname in ("u", "v") and name == "plotato_add_curved_quiver":
                decls.append(f"    double {var}[4] = {{0.8, 1.0, 0.6, 0.9}};")
            elif pname in ("x", "y") and name == "plotato_add_curved_quiver":
                decls.append(f"    double {var}[2] = {{0.0, 1.0}};")
            elif "temp" in pname:
                decls.append(f"    double {var}[3] = {{295.0, 315.0, 335.0}};")
            elif "pressure" in pname:
                decls.append(f"    double {var}[3] = {{1000.0, 700.0, 500.0}};")
            elif "pvalue" in pname or pname in ("p_top", "p_bottom"):
                decls.append(f"    double {var}[3] = {{1e-3, 2e-6, 4e-9}};")
            elif "freq" in pname:
                decls.append(f"    double {var}[3] = {{10.0, 100.0, 1000.0}};")
            elif "phi" in pname or "psi" in pname:
                decls.append(f"    double {var}[3] = {{-62.0, -58.0, -120.0}};")
            else:
                decls.append(f"    double {var}[3] = {{0.25, 0.50, 0.75}};")
            call_args.append(var)
        elif ptype_clean == "const size_t *":
            var = pname
            if pname in ("group_lens", "cell_lens"):
                decls.append(f"    size_t {var}[2] = {{3, 3}};")
            elif pname == "counts":
                decls.append(f"    size_t {var}[6] = {{40, 32, 24, 38, 29, 20}};")
            else:
                decls.append(f"    size_t {var}[3] = {{0, 1, 0}};")
            call_args.append(var)
        elif ptype_clean == "size_t *":
            var = pname
            decls.append(f"    size_t {var}[3] = {{0, 0, 0}};")
            call_args.append(var)
        elif ptype_clean == "const int32_t *":
            var = pname
            decls.append(f"    int32_t {var}[6] = {{1, 1, 0, 1, 0, 1}};")
            call_args.append(var)
        elif ptype_clean == "const uint32_t *":
            var = pname
            if pname == "axes_ids":
                decls.append(f"    uint32_t {var}[2] = {{0, 1}};")
            else:
                decls.append(f"    uint32_t {var}[3] = {{0, 1, 0}};")
            call_args.append(var)
        elif ptype_clean == "const uint64_t *":
            var = pname
            decls.append(f"    uint64_t {var}[4] = {{1, 2, 3, 3}};")
            call_args.append(var)
        else:
            call_args.append(_default_c_scalar(pname, ptype_clean, name))

    lines: list[str] = ['#include "plotato.h"', "", "int main(void) {"]
    lines.extend(decls)
    if needs_fig:
        lines.append(
            f"    PlotatoFigure *fig = plotato_figure_new(1, {n_axes_fig}, 6.0, 4.0, 150.0);"
        )

    call_expr = f"{name}({', '.join(call_args)})"
    if "PlotatoBuffer" in ret:
        lines.append(f"    PlotatoBuffer out = {call_expr};")
        lines.append("    plotato_free_buffer(out);")
    elif "PlotatoFigure" in ret:
        lines.append(f"    PlotatoFigure *out = {call_expr};")
        lines.append("    PlotatoBuffer svg = plotato_render_svg(out);")
        lines.append("    plotato_free_buffer(svg);")
        lines.append("    plotato_figure_free(out);")
    else:
        lines.append(f"    {call_expr};")

    if needs_fig:
        lines.append("    PlotatoBuffer svg = plotato_render_svg(fig);")
        lines.append("    plotato_free_buffer(svg);")
        lines.append("    plotato_figure_free(fig);")

    lines.append("    return 0;")
    lines.append("}")
    return "\n".join(lines)
