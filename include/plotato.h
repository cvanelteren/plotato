/*
 * Plotato C ABI Header (C99 / C++ compatible)
 *
 * Links against `libplotato_ffi` (built from `crates/plotato-ffi`).
 *
 * Conventions:
 * - Functions returning `int32_t` return `0` on success and `-1` on error.
 * - Functions returning `PlotatoFigure *` return `NULL` on error.
 * - Functions returning `PlotatoBuffer` return `{ NULL, 0, 0 }` on error.
 * - On any error, call `plotato_last_error()` on the same thread for a
 *   borrowed UTF-8 diagnostic string (valid until the next Plotato call on
 *   that thread).
 * - Release every non-null `PlotatoFigure *` with `plotato_figure_free()`
 *   and every returned `PlotatoBuffer` with `plotato_free_buffer()`.
 */

#ifndef PLOTATO_H
#define PLOTATO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque Plotato figure handle. */
typedef struct PlotatoFigure PlotatoFigure;

/**
 * Owned byte buffer returned by Plotato serialization and render functions.
 *
 * For UTF-8 text outputs (`plotato_figure_to_json`, `plotato_render_svg`,
 * `plotato_render_html`), `len` is the exact UTF-8 byte length and a trailing
 * NUL terminator is also written at `ptr[len]`.
 *
 * Always release with `plotato_free_buffer()`.
 */
typedef struct PlotatoBuffer {
    uint8_t *ptr;
    size_t len;
    size_t cap;
} PlotatoBuffer;

/**
 * Return the most recent error message for the calling thread as a borrowed
 * NUL-terminated UTF-8 string, or `NULL` if the previous call succeeded.
 */
const char *plotato_last_error(void);

/**
 * Create a new `nrows x ncols` figure.
 *
 * Pass `width_in <= 0.0` and `height_in <= 0.0` for automatic UltraPlot sizing.
 * Pass `dpi == 0.0` to use the default DPI (`150.0`).
 */
PlotatoFigure *plotato_figure_new(
    uint32_t nrows,
    uint32_t ncols,
    double width_in,
    double height_in,
    double dpi
);

/** Deserialize a figure from a NUL-terminated UTF-8 `FigureSpec` JSON string. */
PlotatoFigure *plotato_figure_from_json(const char *json_utf8);

/** Serialize a figure to pretty-printed UTF-8 JSON. */
PlotatoBuffer plotato_figure_to_json(const PlotatoFigure *fig);

/** Free a figure handle. Passing `NULL` is a safe no-op. */
void plotato_figure_free(PlotatoFigure *fig);

/**
 * Add a 2D line series to subplot `ax_idx`.
 *
 * `label` and `color` may be `NULL` or empty for defaults.
 * Pass `linewidth <= 0.0` to use the theme default line width.
 */
int32_t plotato_add_line(
    PlotatoFigure *fig,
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
int32_t plotato_add_scatter(
    PlotatoFigure *fig,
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
int32_t plotato_add_bar(
    PlotatoFigure *fig,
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
int32_t plotato_add_heatmap(
    PlotatoFigure *fig,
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
int32_t plotato_format_axes(
    PlotatoFigure *fig,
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
int32_t plotato_add_legend(
    PlotatoFigure *fig,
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
int32_t plotato_add_colorbar(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *side,
    const char *cmap,
    double vmin,
    double vmax,
    const char *label
);

/**
 * Configure subplot `axes_id` as a native ternary simplex diagram.
 *
 * Pass `scale <= 0.0` for default (`1.0`), `nticks == 0` for default (`5`).
 * `tlabel`, `llabel`, and `rlabel` may be `NULL` or empty to omit vertex labels.
 */
int32_t plotato_set_ternary(
    PlotatoFigure *fig,
    uint32_t axes_id,
    double scale,
    uint32_t nticks,
    const char *tlabel,
    const char *llabel,
    const char *rlabel
);

/**
 * Project barycentric `(t, l, r)` points of length `len` onto the equilateral
 * simplex and add a scatter series to subplot `axes_id`.
 *
 * `color` may be `NULL` or empty for the next cycle color; pass `size <= 0.0`
 * for the theme default marker area in pt^2.
 */
int32_t plotato_add_ternary_scatter(
    PlotatoFigure *fig,
    uint32_t axes_id,
    const double *t,
    const double *l,
    const double *r,
    size_t len,
    const char *color,
    double size
);

/**
 * Add a rounded callout card at `(x, y, w, h)` on subplot `axes_id`.
 *
 * `title`, `body`, and `accent` may be `NULL` or empty.
 */
int32_t plotato_add_card(
    PlotatoFigure *fig,
    uint32_t axes_id,
    double x,
    double y,
    double w,
    double h,
    const char *title,
    const char *body,
    const char *accent
);

/**
 * Add a deterministic collision-avoiding beeswarm plot to subplot `axes_id`.
 *
 * `group_values` is a flat array concatenating all `n_groups` sample groups,
 * where group `g` contains `group_lens[g]` elements.
 * `group_labels` may be `NULL`, or an array of `n_groups` optional UTF-8 strings.
 * Pass `max_width <= 0.0` for default (`0.72`), `marker_size <= 0.0` for default (`22.0`).
 * Pass `horizontal != 0` for horizontal orientation (values on x, categories on y).
 */
int32_t plotato_add_beeswarm(
    PlotatoFigure *fig,
    uint32_t axes_id,
    const double *group_values,
    const size_t *group_lens,
    const char *const *group_labels,
    size_t n_groups,
    double max_width,
    double marker_size,
    int32_t horizontal
);

/**
 * Add a dodged grouped boxplot to subplot `axes_id`.
 *
 * `cell_lens` has length `n_hues * n_categories` in hue-major order
 * (`cell_lens[h * n_categories + c]`), and `cell_values` concatenates all
 * samples in that order.
 * `category_labels` and `hue_labels` may be `NULL` or arrays of optional UTF-8 strings.
 * Pass `group_width <= 0.0` for default (`0.78`); `horizontal != 0` for horizontal boxes.
 */
int32_t plotato_add_grouped_boxplot(
    PlotatoFigure *fig,
    uint32_t axes_id,
    const char *const *category_labels,
    size_t n_categories,
    const char *const *hue_labels,
    size_t n_hues,
    const double *cell_values,
    const size_t *cell_lens,
    double group_width,
    int32_t horizontal
);

/**
 * Add a dodged grouped violin plot to subplot `axes_id`.
 *
 * `cell_lens` has length `n_hues * n_categories` in hue-major order
 * (`cell_lens[h * n_categories + c]`), and `cell_values` concatenates all
 * samples in that order.
 * `category_labels` and `hue_labels` may be `NULL` or arrays of optional UTF-8 strings.
 * Pass `group_width <= 0.0` for default (`0.80`); `horizontal != 0` for horizontal violins.
 */
int32_t plotato_add_grouped_violin(
    PlotatoFigure *fig,
    uint32_t axes_id,
    const char *const *category_labels,
    size_t n_categories,
    const char *const *hue_labels,
    size_t n_hues,
    const double *cell_values,
    const size_t *cell_lens,
    double group_width,
    int32_t horizontal
);

/**
 * Add a squarified treemap with `len` items to subplot `axes_id`.
 *
 * `labels` may be `NULL` to omit text labels, or an array of `len` optional
 * NUL-terminated UTF-8 strings (`NULL` elements are treated as empty).
 * Pass `pad < 0.0` for the default inter-tile gap (`0.015`).
 * Pass non-zero `show_values` to append numeric values beneath labels.
 */
int32_t plotato_add_treemap(
    PlotatoFigure *fig,
    uint32_t axes_id,
    const char *const *labels,
    const double *values,
    size_t len,
    double pad,
    int32_t show_values
);

/**
 * Add a layered Sankey flow diagram with `len` directed edges to subplot `axes_id`.
 *
 * `sources`, `targets`, and `values` must each have `len` entries.
 * Pass `node_width <= 0.0`, `node_pad < 0.0`, or `flow_alpha <= 0.0` for defaults
 * (`0.035`, `0.04`, and `0.72` respectively).
 * Pass non-zero `show_values` to append node totals to node labels.
 */
int32_t plotato_add_sankey(
    PlotatoFigure *fig,
    uint32_t axes_id,
    const char *const *sources,
    const char *const *targets,
    const double *values,
    size_t len,
    double node_width,
    double node_pad,
    double flow_alpha,
    int32_t show_values
);

/**
 * Add a curved quiver vector field (RK4 streamline arrows) to subplot `axes_id`.
 *
 * `x` has length `nx`, `y` has length `ny`, and row-major `u` and `v` each have
 * `ny * nx` entries. Pass `density <= 0.0` for the default seed density (`1.2`).
 * `cmap` may be `NULL` or empty to use the next cycle color.
 */
int32_t plotato_add_curved_quiver(
    PlotatoFigure *fig,
    uint32_t axes_id,
    const double *x,
    size_t nx,
    const double *y,
    size_t ny,
    const double *u,
    const double *v,
    double density,
    const char *cmap
);

/**
 * Add a native circular chord diagram for a row-major `n * n` flow matrix
 * to subplot `axes_id`.
 *
 * `labels` may be `NULL` (defaults to `"N0"`, `"N1"`, ...), or an array of `n`
 * optional NUL-terminated UTF-8 strings.
 * Pass `gap_deg < 0.0` for default (`1.2`) and `alpha <= 0.0` for default (`0.52`).
 */
int32_t plotato_add_chord(
    PlotatoFigure *fig,
    uint32_t axes_id,
    const double *matrix,
    size_t n,
    const char *const *labels,
    double gap_deg,
    double alpha
);

/**
 * Add a native parallel coordinates plot to subplot `axes_id`.
 *
 * `columns` is an array of `n_cols` (`>= 2`) UTF-8 column names.
 * `rows_flat` is a row-major `n_rows * n_cols` matrix of observation values.
 * `group_ids` may be `NULL` (all rows in group `0`), or an array of `n_rows` indices.
 * `group_labels` may be `NULL` (no legend labels), or an array of `n_groups` strings.
 * Pass `normalize != 0` for per-column `[0, 1]` normalization, and `curved != 0`
 * for smooth cubic Catmull-Rom curves.
 */
int32_t plotato_add_parallel_coords(
    PlotatoFigure *fig,
    uint32_t axes_id,
    const char *const *columns,
    size_t n_cols,
    const double *rows_flat,
    size_t n_rows,
    const size_t *group_ids,
    const char *const *group_labels,
    size_t n_groups,
    int32_t normalize,
    int32_t curved
);

/**
 * Add a native radar / spider chart to subplot `axes_id`.
 *
 * `axes_labels` may be `NULL` (defaults to `"V0"`, `"V1"`, ...) or an array of
 * `n_axes` (`>= 3`) UTF-8 labels.
 * `series_labels` may be `NULL` or an array of `n_series` UTF-8 labels.
 * `series_flat` is a row-major `n_series * n_axes` array of values.
 * Pass `n_rings == 0` for default (`4`), `circular != 0` for circular rings,
 * `fill_alpha < 0.0` for default (`0.24`), or `fill_alpha == 0.0` for outline-only.
 */
int32_t plotato_add_radar(
    PlotatoFigure *fig,
    uint32_t axes_id,
    const char *const *axes_labels,
    size_t n_axes,
    const char *const *series_labels,
    const double *series_flat,
    size_t n_series,
    uint32_t n_rings,
    int32_t circular,
    double fill_alpha
);

/** Render `fig` to publication vector SVG (UTF-8). */
PlotatoBuffer plotato_render_svg(const PlotatoFigure *fig);

/**
 * Render `fig` to RGBA8 PNG bytes at `dpi` via `wgpu`.
 *
 * Pass `dpi == 0.0` to use the figure's configured DPI.
 */
PlotatoBuffer plotato_render_png(const PlotatoFigure *fig, double dpi);

/** Render `fig` to publication vector PDF bytes. */
PlotatoBuffer plotato_render_pdf(const PlotatoFigure *fig);

/** Render `fig` to a standalone interactive HTML5 document (UTF-8). */
PlotatoBuffer plotato_render_html(const PlotatoFigure *fig);

/** Release a `PlotatoBuffer` returned by Plotato. Safe no-op on empty/null buffers. */
void plotato_free_buffer(PlotatoBuffer buf);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* PLOTATO_H */
