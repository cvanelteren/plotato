/*
 * MegaPlot C ABI Header (C99 / C++ compatible)
 *
 * Links against `libmegaplot_ffi` (built from `crates/megaplot-ffi`).
 *
 * Conventions:
 * - Functions returning `int32_t` return `0` on success and `-1` on error.
 * - Functions returning `MegaPlotFigure *` return `NULL` on error.
 * - Functions returning `MegaPlotBuffer` return `{ NULL, 0, 0 }` on error.
 * - On any error, call `megaplot_last_error()` on the same thread for a
 *   borrowed UTF-8 diagnostic string (valid until the next MegaPlot call on
 *   that thread).
 * - Release every non-null `MegaPlotFigure *` with `megaplot_figure_free()`
 *   and every returned `MegaPlotBuffer` with `megaplot_free_buffer()`.
 */

#ifndef MEGAPLOT_H
#define MEGAPLOT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque MegaPlot figure handle. */
typedef struct MegaPlotFigure MegaPlotFigure;

/**
 * Owned byte buffer returned by MegaPlot serialization and render functions.
 *
 * For UTF-8 text outputs (`megaplot_figure_to_json`, `megaplot_render_svg`,
 * `megaplot_render_html`), `len` is the exact UTF-8 byte length and a trailing
 * NUL terminator is also written at `ptr[len]`.
 *
 * Always release with `megaplot_free_buffer()`.
 */
typedef struct MegaPlotBuffer {
    uint8_t *ptr;
    size_t len;
    size_t cap;
} MegaPlotBuffer;

/**
 * Return the most recent error message for the calling thread as a borrowed
 * NUL-terminated UTF-8 string, or `NULL` if the previous call succeeded.
 */
const char *megaplot_last_error(void);

/**
 * Create a new `nrows x ncols` figure.
 *
 * Pass `width_in <= 0.0` and `height_in <= 0.0` for automatic UltraPlot sizing.
 * Pass `dpi == 0.0` to use the default DPI (`150.0`).
 */
MegaPlotFigure *megaplot_figure_new(
    uint32_t nrows,
    uint32_t ncols,
    double width_in,
    double height_in,
    double dpi
);

/** Deserialize a figure from a NUL-terminated UTF-8 `FigureSpec` JSON string. */
MegaPlotFigure *megaplot_figure_from_json(const char *json_utf8);

/** Serialize a figure to pretty-printed UTF-8 JSON. */
MegaPlotBuffer megaplot_figure_to_json(const MegaPlotFigure *fig);

/** Free a figure handle. Passing `NULL` is a safe no-op. */
void megaplot_figure_free(MegaPlotFigure *fig);

/**
 * Add a 2D line series to subplot `ax_idx`.
 *
 * `label` and `color` may be `NULL` or empty for defaults.
 * Pass `linewidth <= 0.0` to use the theme default line width.
 */
int32_t megaplot_add_line(
    MegaPlotFigure *fig,
    uint32_t ax_idx,
    const double *x,
    const double *y,
    size_t n,
    const char *label,
    const char *color,
    double linewidth
);

/**
 * Add a 2D scatter series to subplot `ax_idx`.
 *
 * `size` is marker area in pt^2 (pass `<= 0.0` for theme default).
 * `label` and `color` may be `NULL` or empty for defaults.
 */
int32_t megaplot_add_scatter(
    MegaPlotFigure *fig,
    uint32_t ax_idx,
    const double *x,
    const double *y,
    size_t n,
    double size,
    const char *label,
    const char *color
);

/**
 * Add a vertical bar series to subplot `ax_idx`.
 *
 * Pass `width <= 0.0` for default bar width (`0.8`).
 * `label` and `color` may be `NULL` or empty for defaults.
 */
int32_t megaplot_add_bar(
    MegaPlotFigure *fig,
    uint32_t ax_idx,
    const double *x,
    const double *h,
    size_t n,
    double width,
    const char *label,
    const char *color
);

/**
 * Add a 2D heatmap (`nrows * ncols` row-major values) to subplot `ax_idx`.
 *
 * `cmap` may be `NULL` or empty for the theme's default sequential colormap.
 */
int32_t megaplot_add_heatmap(
    MegaPlotFigure *fig,
    uint32_t ax_idx,
    const double *z,
    size_t nrows,
    size_t ncols,
    const char *cmap
);

/**
 * Set optional `title`, `xlabel`, and `ylabel` on subplot `ax_idx`.
 *
 * Passing `NULL` leaves the corresponding field unchanged; passing `""` clears it.
 */
int32_t megaplot_format_axes(
    MegaPlotFigure *fig,
    uint32_t ax_idx,
    const char *title,
    const char *xlabel,
    const char *ylabel
);

/**
 * Add an automatic legend for subplot `ax_idx`.
 *
 * `loc` accepts strings such as `"upper right"`, `"ur"`, `"upper left"`,
 * `"lower left"`, `"lower right"`, `"outer top"`, `"outer bottom"`, etc.
 * Passing `NULL` or empty defaults to `"upper right"`.
 */
int32_t megaplot_add_legend(
    MegaPlotFigure *fig,
    uint32_t ax_idx,
    const char *loc
);

/**
 * Add a colorbar attached to subplot `ax_idx`.
 *
 * `side` accepts `"right"`/`"r"`, `"left"`/`"l"`, `"top"`/`"t"`, `"bottom"`/`"b"`
 * (`NULL`/empty defaults to `"right"`).
 * `cmap` and `label` may be `NULL` or empty for defaults.
 */
int32_t megaplot_add_colorbar(
    MegaPlotFigure *fig,
    uint32_t ax_idx,
    const char *side,
    const char *cmap,
    double vmin,
    double vmax,
    const char *label
);

/** Render `fig` to publication vector SVG (UTF-8). */
MegaPlotBuffer megaplot_render_svg(const MegaPlotFigure *fig);

/**
 * Render `fig` to RGBA8 PNG bytes at `dpi` via `wgpu`.
 *
 * Pass `dpi == 0.0` to use the figure's configured DPI.
 */
MegaPlotBuffer megaplot_render_png(const MegaPlotFigure *fig, double dpi);

/** Render `fig` to publication vector PDF bytes. */
MegaPlotBuffer megaplot_render_pdf(const MegaPlotFigure *fig);

/** Render `fig` to a standalone interactive HTML5 document (UTF-8). */
MegaPlotBuffer megaplot_render_html(const MegaPlotFigure *fig);

/** Release a `MegaPlotBuffer` returned by MegaPlot. Safe no-op on empty/null buffers. */
void megaplot_free_buffer(MegaPlotBuffer buf);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* MEGAPLOT_H */
