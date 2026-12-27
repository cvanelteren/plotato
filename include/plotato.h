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

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifndef __cplusplus
#include <stdbool.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque Plotato figure handle. */
typedef struct PlotatoFigure PlotatoFigure;

/**
 * Owned byte buffer returned by Plotato serialization and render functions.
 *
 * For UTF-8 text outputs (`plotato_figure_to_json`, `plotato_render_svg`,
 * `plotato_render_html`, `plotato_render_embed_html`), `len` is the exact
 * UTF-8 byte length and a trailing NUL terminator is also written at `ptr[len]`.
 *
 * Always release with `plotato_free_buffer()`.
 */
typedef struct PlotatoBuffer {
    uint8_t *ptr;
    size_t len;
    size_t cap;
} PlotatoBuffer;

/** Optional styling overrides for `plotato_add_line_styled()`. All fields are nullable/zero-init safe. */
typedef struct PlotatoLineOpts {
    const char *linestyle;
    const char *marker;
    double alpha;
    const char *step;
} PlotatoLineOpts;

/** Optional styling overrides for `plotato_add_scatter_styled()`. All fields are nullable/zero-init safe. */
typedef struct PlotatoScatterOpts {
    const char *marker;
    double alpha;
    const double *c_values;
    const char *cmap;
} PlotatoScatterOpts;

/** Optional styling overrides for `plotato_add_bar_styled()`. All fields are nullable/zero-init safe. */
typedef struct PlotatoBarOpts {
    int32_t horizontal;
    const double *bottoms;
    const char *hatch;
    const char *const *category_labels;
} PlotatoBarOpts;

/**
 * Optional styling overrides for `plotato_add_heatmap_styled()`.
 *
 * Pass `NaN` for `vmin`/`vmax` to auto-scale from the data range.
 * Pass `has_extent != 0` to apply `extent = { xmin, xmax, ymin, ymax }`.
 */
typedef struct PlotatoHeatmapOpts {
    double vmin;
    double vmax;
    int32_t has_extent;
    double extent[4];
    int32_t origin_lower;
    const char *interpolation;
} PlotatoHeatmapOpts;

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

/**
 * Atomically apply an RFC 6902 JSON Patch string (NUL-terminated UTF-8) to `fig`.
 *
 * Returns `0` on success, or `-1` on error (leaving `fig` completely untouched).
 */
int32_t plotato_figure_apply_patch(PlotatoFigure *fig, const char *patch_json);

/** Free a figure handle. Passing `NULL` is a safe no-op. */
void plotato_figure_free(PlotatoFigure *fig);

/**
 * Set the active figure theme by name (`"light"`, `"dark"`, `"paper"`,
 * `"presentation"`, `"ultraplot"`, `"publication"`, `"nature"`,
 * `"nature_minimal"`, etc.).
 */
int32_t plotato_set_theme(PlotatoFigure *fig, const char *theme_name);

/**
 * Set or clear the figure-level super-title.
 *
 * Passing `NULL` or `""` clears the suptitle.
 */
int32_t plotato_figure_set_suptitle(PlotatoFigure *fig, const char *suptitle);

/**
 * Set subplot horizontal (`wspace_pt`) and vertical (`hspace_pt`) spacing in points.
 *
 * Negative or `NaN` values leave the corresponding spacing unchanged.
 */
int32_t plotato_figure_set_spacing(
    PlotatoFigure *fig,
    double wspace_pt,
    double hspace_pt
);

/**
 * Set explicit x and/or y axis data limits on subplot `ax_idx`.
 *
 * Pass `NaN` for any bound to leave it unchanged.
 */
int32_t plotato_set_axes_limits(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    double xmin,
    double xmax,
    double ymin,
    double ymax
);

/**
 * Set Tufte-style x and/or y spine clipping bounds on subplot `ax_idx`
 * without altering data limits.
 *
 * Pass `NaN` for any bound to leave it unchanged.
 */
int32_t plotato_set_axes_spine_bounds(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    double xlo,
    double xhi,
    double ylo,
    double yhi
);

/**
 * Enable (`inbounds != 0`) or disable (`inbounds == 0`) 1D in-bounds
 * auto-scaling on subplot `ax_idx`.
 */
int32_t plotato_set_axes_inbounds(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    int32_t inbounds
);

/**
 * Register a single font file (`.ttf`, `.otf`, `.ttc`) at runtime for all
 * rendering backends.
 *
 * Returns the number of newly registered fonts (`1` if newly registered, `0`
 * if already registered) or `-1` on error.
 */
int32_t plotato_register_font_file(const char *path);

/**
 * Recursively scan `dir` and register all `.ttf`, `.otf`, and `.ttc` font
 * files at runtime for all rendering backends.
 *
 * Returns the number of newly registered font files (`>= 0`) or `-1` on error.
 */
int32_t plotato_register_font_dir(const char *dir);

/**
 * Set the x and/or y axis scale on subplot `ax_idx` (`"linear"`, `"log"`,
 * `"symlog"`, `"datetime"`, `"logit"`, `"asinh"`, etc.).
 *
 * Passing `NULL` or `""` leaves the corresponding axis scale unchanged.
 */
int32_t plotato_set_axes_scale(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *xscale,
    const char *yscale
);

/** Enable (`visible != 0`) or disable (`visible == 0`) major gridlines on subplot `ax_idx`. */
int32_t plotato_set_axes_grid(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    int32_t visible
);

/**
 * Configure a `DateTime` tick formatter on subplot `ax_idx`.
 *
 * `axis`: `0` for x-axis, `1` for y-axis.
 * `fmt`: optional strftime pattern (e.g. `"%Y-%m-%d"`, `"%b %Y"`); `NULL` or `""`
 * selects adaptive concise formatting.
 * `tz_offset_secs`: UTC offset in seconds (e.g. `0` for UTC, `3600` for UTC+1).
 */
int32_t plotato_set_axes_date_format(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    int32_t axis,
    const char *fmt,
    int32_t tz_offset_secs
);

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
 * Add a 2D line series with optional styling (`PlotatoLineOpts`) to subplot `ax_idx`.
 *
 * `opts` may be `NULL` for defaults; inside `opts`, `alpha <= 0.0` or `NaN` defaults to `1.0`.
 */
int32_t plotato_add_line_styled(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *x,
    const double *y,
    size_t n,
    const char *label,
    const char *color,
    double linewidth,
    const PlotatoLineOpts *opts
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
 * Add a 2D scatter series with optional styling (`PlotatoScatterOpts`) to subplot `ax_idx`.
 *
 * `opts` may be `NULL` for defaults; when `opts->c_values` is non-null it must have `n` elements.
 */
int32_t plotato_add_scatter_styled(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *x,
    const double *y,
    size_t n,
    double size,
    const char *label,
    const char *color,
    const PlotatoScatterOpts *opts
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
 * Add a vertical or horizontal bar series with optional styling (`PlotatoBarOpts`) to subplot `ax_idx`.
 *
 * `opts` may be `NULL` for defaults.
 */
int32_t plotato_add_bar_styled(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *x,
    const double *h,
    size_t n,
    double width,
    const char *label,
    const char *color,
    const PlotatoBarOpts *opts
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
 * Add a 2D heatmap with optional styling (`PlotatoHeatmapOpts`) to subplot `ax_idx`.
 *
 * `opts` may be `NULL` for defaults (`vmin`/`vmax` `NaN` = auto).
 */
int32_t plotato_add_heatmap_styled(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *z,
    size_t nrows,
    size_t ncols,
    const char *cmap,
    const PlotatoHeatmapOpts *opts
);

/**
 * Add a 1D histogram series to subplot `ax_idx`.
 *
 * Pass `bins == 0` for automatic bin selection; pass `density != 0` to normalize to a PDF.
 * `label` and `color` may be `NULL` or empty for defaults.
 */
int32_t plotato_add_hist(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *values,
    size_t n,
    size_t bins,
    int32_t density,
    const char *label,
    const char *color
);

/**
 * Add a 2D error-bar series to subplot `ax_idx`.
 *
 * `yerr` may be `NULL` or an array of length `n`.
 * `label` and `color` may be `NULL` or empty; pass `linewidth <= 0.0` for theme default.
 */
int32_t plotato_add_errorbar(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *x,
    const double *y,
    const double *yerr,
    size_t n,
    const char *label,
    const char *color,
    double linewidth
);

/**
 * Add a shaded fill-between band between `y1` and `y2` along `x` to subplot `ax_idx`.
 *
 * `y2` may be `NULL` to fill against `0.0`.
 * Pass `alpha <= 0.0` for default (`0.35`). `label` and `color` may be `NULL` or empty.
 */
int32_t plotato_add_fill_between(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *x,
    const double *y1,
    const double *y2,
    size_t n,
    const char *label,
    const char *color,
    double alpha
);

/**
 * Add line (`filled == 0`) or filled (`filled != 0`) contours on an `nrows x ncols` grid
 * (`x` length `ncols`, `y` length `nrows`, row-major `z` length `nrows * ncols`) to subplot `ax_idx`.
 *
 * If `levels` is `NULL`, `n_levels` auto-levels are computed (`n_levels == 0` defaults to 8).
 * `extend` accepts `NULL`/`""`/`"neither"`, `"min"`, `"max"`, or `"both"`.
 * `cmap` may be `NULL`/empty for default sequential colormap; `alpha <= 0.0` defaults to `1.0`.
 */
int32_t plotato_add_contour(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *x,
    const double *y,
    const double *z,
    size_t nrows,
    size_t ncols,
    const double *levels,
    size_t n_levels,
    int32_t filled,
    const char *extend,
    const char *cmap,
    double alpha
);

/**
 * Add a text annotation at data coordinates `(x, y)` on subplot `ax_idx`.
 *
 * Pass `fontsize <= 0.0` for theme default font size; `color` may be `NULL` or empty.
 */
int32_t plotato_add_annotation(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *text,
    double x,
    double y,
    double fontsize,
    const char *color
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
 * Add a mappable-synced colorbar attached to subplot `ax_idx`, automatically
 * deriving `colormap`, `vmin`, `vmax` (and `extend` for contours) from a plotted series.
 *
 * Pass `series_idx < 0` to select the most recent colormapped series on `ax_idx`,
 * or a 0-based series index on `ax_idx`.
 * `side` and `label` may be `NULL` or empty (`side` defaults to `"right"`).
 */
int32_t plotato_add_series_colorbar(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    int32_t series_idx,
    const char *side,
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
 * Add a publication-grade raincloud plot (half-KDE cloud + compact quartile box
 * + deterministic beeswarm rain) to subplot `axes_id`.
 *
 * `group_values` concatenates all `n_groups` sample groups according to `group_lens`.
 * `group_labels` may be `NULL`, or an array of `n_groups` optional UTF-8 strings.
 * Pass `horizontal != 0` for horizontal orientation (values on x, categories on y).
 * Pass `width <= 0.0` for the default cloud width (`0.38`).
 * Pass non-zero `show_box`, `show_means`, or `show_rain` to enable those layers.
 */
int32_t plotato_add_raincloud(
    PlotatoFigure *fig,
    uint32_t axes_id,
    const double *group_values,
    const size_t *group_lens,
    const char *const *group_labels,
    size_t n_groups,
    int32_t horizontal,
    double width,
    int32_t show_box,
    int32_t show_means,
    int32_t show_rain
);

/**
 * Add a stacked overlapping KDE ridgeline (joy) plot to subplot `axes_id`.
 *
 * `group_values` concatenates all `n_groups` sample groups according to `group_lens`.
 * `group_labels` may be `NULL`, or an array of `n_groups` optional UTF-8 strings.
 * Pass `overlap <= 0.0` for the default vertical overlap ratio (`1.5`).
 * Pass `bandwidth <= 0.0` for automatic Silverman KDE bandwidth selection.
 * Pass non-zero `show_medians` to draw vertical median ticks on each ridge.
 * `cmap` may be `NULL` or empty to use the active theme color cycle.
 */
int32_t plotato_add_ridgeline(
    PlotatoFigure *fig,
    uint32_t axes_id,
    const double *group_values,
    const size_t *group_lens,
    const char *const *group_labels,
    size_t n_groups,
    double overlap,
    double bandwidth,
    int32_t show_medians,
    const char *cmap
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
 * Add a differential-expression volcano plot (`log2fc` vs `-log10(pvalues)`)
 * to subplot `axes_id`.
 *
 * `labels` may be `NULL` to omit gene/feature callouts, or an array of `len`
 * optional NUL-terminated UTF-8 strings.
 * Pass `fc_thresh < 0.0` for default (`1.0`); pass `p_thresh <= 0.0` for default (`0.05`).
 */
int32_t plotato_add_volcano(
    PlotatoFigure *fig,
    uint32_t axes_id,
    const double *log2fc,
    const double *pvalues,
    const char *const *labels,
    size_t len,
    double fc_thresh,
    double p_thresh,
    size_t top_n_labels
);

/**
 * Add a meta-analysis / effect-size forest plot with `len` entries to subplot `axes_id`.
 *
 * `labels` may be `NULL` for automatic `"Study 1"`, ... labels.
 * `weights` may be `NULL` for automatic inverse-variance marker scaling.
 * Pass non-zero `show_pooled` to append an automatic fixed-effect pooled summary diamond.
 */
int32_t plotato_add_forest(
    PlotatoFigure *fig,
    uint32_t axes_id,
    const char *const *labels,
    const double *estimates,
    const double *ci_low,
    const double *ci_high,
    const double *weights,
    size_t len,
    double null_value,
    int32_t show_pooled
);

/**
 * Add a Normal Q-Q plot for `len` samples to subplot `axes_id`.
 *
 * Pass non-zero `show_ci` to draw the pointwise normal confidence envelope.
 * Pass `ci_level <= 0.0` for default (`0.95`).
 */
int32_t plotato_add_qqplot(
    PlotatoFigure *fig,
    uint32_t axes_id,
    const double *samples,
    size_t len,
    int32_t show_ci,
    double ci_level
);

/**
 * Add a Bland-Altman method-comparison plot for paired arrays `m1` and `m2`
 * of length `len` to subplot `axes_id`.
 *
 * Pass `loa_sd <= 0.0` for default (`1.96`).
 * Pass non-zero `show_band` to shade the region between the limits of agreement.
 */
int32_t plotato_add_bland_altman(
    PlotatoFigure *fig,
    uint32_t axes_id,
    const double *m1,
    const double *m2,
    size_t len,
    double loa_sd,
    int32_t show_band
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

/**
 * Add Strogatz-style equilibrium and bifurcation markers to subplot `ax_idx`.
 *
 * `stability_codes` has length `n` with values:
 *   `1` = Stable (filled circle), `-1` = Unstable (open circle),
 *   `0` = Saddle / half-stable (left half-filled circle),
 *   `2` = Bifurcation (warm-copper diamond).
 * `labels` may be `NULL` or an array of `n` optional NUL-terminated UTF-8 strings.
 * `color` may be `NULL` or empty for the theme's default ink color.
 * Pass `marker_size <= 0.0` for default (`48.0` pt^2).
 */
int32_t plotato_add_fixed_points(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *x,
    const double *y,
    const int32_t *stability_codes,
    const char *const *labels,
    size_t n,
    const char *color,
    double marker_size
);

/**
 * Add a bifurcation branch `(x, y)` partitioned by `stable_flags` (`!= 0` solid stable,
 * `0` dashed unstable) with zero-gap transition midpoints to subplot `ax_idx`.
 *
 * `color` may be `NULL` or empty for the next theme cycle color.
 * Pass `linewidth <= 0.0` for default (`2.0` pt).
 * Pass non-zero `mark_bifurcations` to mark stability-flip transitions with bifurcation diamonds.
 */
int32_t plotato_add_bifurcation(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *x,
    const double *y,
    const int32_t *stable_flags,
    size_t n,
    const char *color,
    double linewidth,
    int32_t mark_bifurcations
);

/**
 * Add a NaN-safe phase-space trajectory `(x, y)` with normalized arc-length
 * directional arrowheads to subplot `ax_idx`.
 *
 * `color` and `label` may be `NULL` or empty for defaults.
 * Pass `linewidth <= 0.0` for default (`1.6` pt).
 */
int32_t plotato_add_trajectory(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *x,
    const double *y,
    size_t n,
    const char *color,
    double linewidth,
    size_t n_arrows,
    const char *label
);

/**
 * Apply a curated cartographic basemap preset to subplot `ax_idx`.
 *
 * `preset` accepts `"physical"`, `"dark"`, `"minimal"`, `"voyager"`, `"ocean"`,
 * `"blueprint"`, and common aliases (case-insensitive).
 */
int32_t plotato_set_basemap(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *preset
);

/**
 * Add a global country-level choropleth over the bundled Natural Earth 110m countries
 * to subplot `ax_idx`.
 *
 * `codes` and `values` each have length `n` (ISO-A3, ISO-A2, canonical names, or aliases).
 * `colormap` may be `NULL` or empty for default (`"Viridis"`).
 * Pass `NaN` for `vmin` and/or `vmax` to auto-scale from finite values.
 * `missing_color` may be `NULL` or empty for the theme-aware default missing fill.
 */
int32_t plotato_add_country_choropleth(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *const *codes,
    const double *values,
    size_t n,
    const char *colormap,
    double vmin,
    double vmax,
    const char *missing_color
);

/**
 * Parse a GeoJSON document and add a choropleth keyed by `value_property` to subplot `ax_idx`.
 *
 * `colormap` may be `NULL` or empty for default (`"Viridis"`).
 * Pass `NaN` for `vmin` and/or `vmax` to auto-scale from finite feature values.
 * `missing_color` may be `NULL` or empty for the theme-aware default missing fill.
 */
int32_t plotato_add_geojson_choropleth(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *geojson,
    const char *value_property,
    const char *colormap,
    double vmin,
    double vmax,
    const char *missing_color
);

/**
 * Add an antimeridian-safe spherical great-circle geodesic between `(lon0, lat0)`
 * and `(lon1, lat1)` to subplot `ax_idx`.
 *
 * `color` and `label` may be `NULL` or empty for defaults.
 * Pass `linewidth <= 0.0` for default (`1.8` pt).
 */
int32_t plotato_add_great_circle(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    double lon0,
    double lat0,
    double lon1,
    double lat1,
    const char *color,
    double linewidth,
    size_t n_arrows,
    const char *label
);

/**
 * Add Tissot's indicatrix spherical circles of radius `radius_km` centered at
 * `(lons[i], lats[i])` (`0 <= i < n`) to subplot `ax_idx`.
 *
 * `color` may be `NULL` or empty for the next theme cycle color.
 * Pass `alpha <= 0.0` or `NaN` for default (`0.38`).
 */
int32_t plotato_add_tissot(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *lons,
    const double *lats,
    size_t n,
    double radius_km,
    const char *color,
    double alpha
);

/**
 * Add a crisp two-tone cartographic North arrow overlay at axes-fraction coordinates
 * `(x_frac, y_frac)` with widget size `size_frac` to subplot `ax_idx`.
 *
 * Pass `size_frac == 0.0` for default (`0.11`).
 * `label` may be `NULL` for default (`"N"`), or `""` to omit the cardinal label.
 */
int32_t plotato_add_north_arrow(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    double x_frac,
    double y_frac,
    double size_frac,
    const char *label
);

/**
 * Add a latitude-aware alternating cartographic geodesic scalebar overlay anchored
 * at axes-fraction coordinates `(x_frac, y_frac)` on subplot `ax_idx`.
 *
 * Pass `length_km <= 0.0` or `NaN` to auto-select a clean cartographic step.
 * `units` accepts `"km"` / `"kilometers"` or `"mi"` / `"miles"` (`NULL`/empty defaults to `"km"`).
 */
int32_t plotato_add_geo_scalebar(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    double x_frac,
    double y_frac,
    double length_km,
    const char *units
);

/**
 * Format an mhchem-like chemical formula or equation string (e.g. `"H2SO4"`,
 * `"Fe^3+"`, `"2 H2 + O2 -> 2 H2O"`) into Unicode typography.
 *
 * Always release the returned buffer with `plotato_free_buffer()`.
 */
PlotatoBuffer plotato_format_chem_formula(const char *expr);

/**
 * Return all 51 canonical built-in geographic projection names separated by `"\n"`.
 *
 * Always release the returned buffer with `plotato_free_buffer()`.
 */
PlotatoBuffer plotato_geo_projection_names(void);

/**
 * Switch subplot `ax_idx` to a built-in geographic projection by name (all 51 projections,
 * including `"spilhaus"`, `"healpix"`, `"natural_earth"`, `"wagner4"`, `"bonne"`, etc.).
 *
 * Pass `NaN` for `center_lon` and/or `center_lat` to use projection defaults.
 */
int32_t plotato_set_axes_geo(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *projection,
    double center_lon,
    double center_lat
);

/**
 * Reproject a 2D geographic scalar raster (`nrows * ncols`, row-major) onto subplot `ax_idx`'s
 * map projection (all 51 projections) via inverse-projection scanlines.
 *
 * Pass `NaN` for `vmin`, `vmax`, and/or `nodata` to auto-scale / disable sentinel masking.
 * Pass `0` for `out_rows` or `out_cols` to use the default resolution (`256 x 512`).
 */
int32_t plotato_add_geo_raster(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *values,
    size_t nrows,
    size_t ncols,
    double lon_min,
    double lon_max,
    double lat_min,
    double lat_max,
    const char *colormap,
    double vmin,
    double vmax,
    const char *interp,
    double nodata,
    size_t out_rows,
    size_t out_cols,
    double alpha
);

/**
 * Configure an equal-area (`"schmidt"`) or equal-angle (`"wulff"`) stereonet grid on `ax_idx`.
 *
 * Pass `grid_spacing_deg <= 0.0` or `NaN` for default (`10.0`).
 */
int32_t plotato_add_stereonet_grid(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *kind,
    double grid_spacing_deg,
    int32_t show_cardinals
);

/** Project geological planes `(strikes_deg, dips_deg)` onto a stereonet on `ax_idx`. */
int32_t plotato_add_stereonet_planes(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *strikes_deg,
    const double *dips_deg,
    size_t n,
    const char *kind,
    const char *color,
    double linewidth
);

/** Project linear poles `(trends_deg, plunges_deg)` onto a stereonet on `ax_idx`. */
int32_t plotato_add_stereonet_poles(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *trends_deg,
    const double *plunges_deg,
    size_t n,
    const char *kind,
    const char *color,
    double marker_size
);

/**
 * Project a stereonet small circle around `(trend_deg, plunge_deg)` with half-angle
 * `half_angle_deg` onto `ax_idx`.
 */
int32_t plotato_add_stereonet_small_circle(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    double trend_deg,
    double plunge_deg,
    double half_angle_deg,
    const char *kind,
    const char *color,
    double linewidth
);

/**
 * Draw a cubic EBSD Inverse Pole Figure (IPF) standard triangle `[001]-[101]-[111]` on `ax_idx`.
 *
 * `dirs_xyz` is a flat array of length `3 * n` (`[x0, y0, z0, ...]`). `labels` may be `NULL`.
 */
int32_t plotato_add_ipf_triangle(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *dirs_xyz,
    size_t n,
    const char *kind,
    int32_t show_grid,
    int32_t color_by_ipf,
    const char *color,
    double marker_size,
    const char *const *labels
);

/** Configure an RF/microwave Smith Chart grid on `ax_idx`. */
int32_t plotato_add_smith_grid(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    int32_t show_admittance,
    int32_t show_vswr_circles
);

/** Plot complex impedance `(z_real, z_imag)` normalized by `z0` onto a Smith Chart on `ax_idx`. */
int32_t plotato_add_smith_impedance(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *z_real,
    const double *z_imag,
    size_t n,
    double z0,
    const char *color,
    double linewidth,
    const char *label
);

/**
 * Configure a Skew-T Log-P atmospheric sounding grid on `ax_idx`.
 *
 * Pass `NaN` or `<= 0.0` for `p_top`/`p_bottom` or `NaN` for `tmin`/`tmax` for defaults.
 */
int32_t plotato_add_skewt_grid(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    double p_top,
    double p_bottom,
    double tmin,
    double tmax
);

/**
 * Plot an atmospheric Skew-T Log-P sounding `(pressure_hpa, temp_c, dewpoint_c)` on `ax_idx`.
 *
 * `dewpoint_c` may be `NULL` to omit the dewpoint profile.
 */
int32_t plotato_add_skewt_sounding(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *pressure_hpa,
    const double *temp_c,
    const double *dewpoint_c,
    size_t n,
    int32_t show_parcel,
    int32_t shade_cape_cin
);

/**
 * Configure a Poincare hyperbolic disk grid on `ax_idx`.
 *
 * Pass `tiling_p == 0 || tiling_q == 0` to omit hyperbolic `{p, q}` tessellation edges.
 */
int32_t plotato_add_poincare_grid(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    int32_t show_rings,
    uint32_t tiling_p,
    uint32_t tiling_q
);

/**
 * Plot hyperbolic geodesic arcs between point pairs in the Poincare unit disk on `ax_idx`.
 *
 * `edges_xy` is a flat array of length `4 * n_edges` (`[x0, y0, x1, y1, ...]`).
 */
int32_t plotato_add_poincare_geodesics(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *edges_xy,
    size_t n_edges,
    const char *color,
    double linewidth,
    double alpha,
    const char *label
);

/** Plot nodes `(x, y)` and optional labels in the Poincare unit disk on `ax_idx`. */
int32_t plotato_add_poincare_nodes(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *x,
    const double *y,
    size_t n,
    const char *const *labels,
    const char *color,
    double marker_size,
    int32_t scale_by_conformal,
    const char *label
);

/** Configure a 3D projected quaternary tetrahedron composition frame on `ax_idx`. */
int32_t plotato_add_quaternary_frame(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    double azim_deg,
    double elev_deg,
    const char *label_a,
    const char *label_b,
    const char *label_c,
    const char *label_d
);

/** Add depth-sorted 3D scatter points `(a, b, c, d)` inside a quaternary tetrahedron on `ax_idx`. */
int32_t plotato_add_quaternary_scatter(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *a,
    const double *b,
    const double *c,
    const double *d,
    size_t n,
    double azim_deg,
    double elev_deg,
    const char *color,
    double marker_size,
    const char *label
);

/** Plot a projected 3D path `(a, b, c, d)` inside a quaternary tetrahedron on `ax_idx`. */
int32_t plotato_add_quaternary_line(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *a,
    const double *b,
    const double *c,
    const double *d,
    size_t n,
    double azim_deg,
    double elev_deg,
    const char *color,
    double linewidth,
    const char *label
);

/**
 * Configure `n` subplots (`axes_ids`) as a broken/split-scale X (`is_y == 0`) or Y (`is_y != 0`)
 * axis over segments `[seg_lo[i], seg_hi[i]]`.
 */
int32_t plotato_configure_broken_axes(
    PlotatoFigure *fig,
    const uint32_t *axes_ids,
    const double *seg_lo,
    const double *seg_hi,
    size_t n,
    int32_t is_y,
    double diagonal_slash_size,
    int32_t apply_ratios
);

/** Plot a reaction coordinate / Jablonski energy-level diagram from a JSON specification on `ax_idx`. */
int32_t plotato_add_energy_diagram(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *spec_json
);

/** Plot a 1D NMR spectrum `(ppm, intensity)` on `ax_idx`. */
int32_t plotato_add_nmr_spectrum(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *ppm,
    const double *intensity,
    size_t n,
    int32_t invert_x,
    int32_t auto_pick_peaks,
    const char *color,
    double linewidth,
    const char *label
);

/** Plot an infrared spectrum `(wavenumber_cm1, response)` on `ax_idx`. */
int32_t plotato_add_ir_spectrum(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *wavenumber_cm1,
    const double *response,
    size_t n,
    int32_t transmittance,
    int32_t show_bands,
    const char *color,
    double linewidth,
    const char *label
);

/** Plot a head-to-tail mass-spectrometry mirror plot on `ax_idx`. */
int32_t plotato_add_ms_mirror(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *query_mz,
    const double *query_int,
    size_t n_query,
    const double *ref_mz,
    const double *ref_int,
    size_t n_ref,
    double mz_tolerance,
    int32_t show_cosine_badge,
    int32_t show_peak_labels,
    const char *query_label,
    const char *ref_label
);

/** Plot a cyclic voltammogram `(potential, current)` on `ax_idx`. */
int32_t plotato_add_cyclic_voltammetry(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *potential,
    const double *current,
    size_t n,
    int32_t iupac,
    int32_t detect_peaks,
    const char *color,
    double linewidth,
    const char *label
);

/** Plot an EIS Nyquist impedance curve `(z_real, z_imag)` on `ax_idx`. */
int32_t plotato_add_nyquist(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *z_real,
    const double *z_imag,
    size_t n,
    int32_t fit_randles,
    const char *color,
    double marker_size,
    const char *label
);

/** Plot EIS Bode magnitude (`|Z|` vs frequency) on `ax_idx`. */
int32_t plotato_add_bode_magnitude(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *frequencies,
    const double *z_real,
    const double *z_imag,
    size_t n,
    const char *color,
    double linewidth,
    const char *label
);

/** Plot EIS Bode phase angle (`phase` vs frequency) on `ax_idx`. */
int32_t plotato_add_bode_phase(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *frequencies,
    const double *z_real,
    const double *z_imag,
    size_t n,
    int32_t negate_phase,
    int32_t show_45deg_line,
    const char *color,
    double linewidth,
    const char *label
);

/** Plot an Arrhenius kinetics regression `(temperatures_k, rate_constants)` on `ax_idx`. */
int32_t plotato_add_arrhenius(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *temperatures_k,
    const double *rate_constants,
    size_t n,
    int32_t log10_mode,
    int32_t show_confidence_band,
    int32_t show_celsius_top,
    const char *color,
    const char *label
);

/** Plot a binary isothermal tie-line with lever-rule phase brackets on `ax_idx`. */
int32_t plotato_add_tie_line(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    double x_alpha,
    double x_beta,
    double temperature,
    double x0,
    const char *alpha_name,
    const char *beta_name,
    int32_t show_brackets
);

/**
 * Render a built-in 2D skeletal chemical structure (`"water"`, `"benzene"`, `"caffeine"`,
 * or `"aspirin"`) onto `ax_idx`.
 *
 * Pass `width <= 0.0` or `NaN` for direct full-axes layout.
 */
int32_t plotato_add_molecule2d_preset(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *name,
    double x,
    double y,
    double width,
    double height
);

/** Compute two-sample Welch's t-test two-sided p-value (returns `NaN` if invalid/insufficient). */
double plotato_welch_ttest_pvalue(
    const double *a,
    size_t na,
    const double *b,
    size_t nb
);

/** Compute two-sided Mann-Whitney U (Wilcoxon rank-sum) p-value (returns `NaN` if invalid/insufficient). */
double plotato_mann_whitney_u_pvalue(
    const double *a,
    size_t na,
    const double *b,
    size_t nb
);

/**
 * Add a statistical significance bracket spanning `[x1, x2]` on `ax_idx`.
 *
 * Pass `NaN` for `y` to auto-stack above plotted data; pass `NaN` for `pvalue` to use `label`.
 */
int32_t plotato_add_stat_bracket(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    double x1,
    double x2,
    double y,
    const char *label,
    double pvalue
);

/**
 * Compute hierarchical clustering leaf order (0-based indices of length `n_rows`)
 * for a row-major `(n_rows x n_cols)` matrix `data`.
 */
int32_t plotato_hierarchical_cluster_order(
    const double *data,
    size_t n_rows,
    size_t n_cols,
    const char *metric,
    const char *method,
    size_t *leaf_order_out
);

/**
 * Cluster rows of a row-major `(n_rows x n_cols)` matrix and render a dendrogram on `ax_idx`.
 *
 * If `leaf_order_out` is non-NULL, writes the `n_rows` 0-based leaf indices into it.
 */
int32_t plotato_add_dendrogram(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *data,
    size_t n_rows,
    size_t n_cols,
    const char *metric,
    const char *method,
    const char *orientation,
    const char *color,
    double linewidth,
    size_t *leaf_order_out
);

/** Plot Kaplan-Meier survival curves for `n_groups` concatenated in `(times, events)` on `ax_idx`. */
int32_t plotato_add_kaplan_meier(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *times,
    const int32_t *events,
    const size_t *group_lens,
    const char *const *group_labels,
    size_t n_groups,
    int32_t show_ci,
    int32_t show_censors,
    int32_t show_median,
    int32_t show_pvalue
);

/**
 * Populate a number-at-risk table aligned to `eval_times` on `ax_idx`.
 *
 * `counts` is a row-major `(n_groups x n_times)` array. `colors` may be `NULL`.
 */
int32_t plotato_add_risk_table(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *const *group_names,
    size_t n_groups,
    const double *eval_times,
    size_t n_times,
    const size_t *counts,
    const char *const *colors
);

/** Fit and plot 4-parameter logistic (4PL) Hill dose-response curves for `n_groups` on `ax_idx`. */
int32_t plotato_add_dose_response(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *doses,
    const double *responses,
    const size_t *group_lens,
    const char *const *group_labels,
    size_t n_groups,
    int32_t show_ic50,
    int32_t show_replicates
);

/**
 * Plot a GWAS Manhattan plot (`chroms`, `positions`, `pvalues`) on `ax_idx`.
 *
 * Pass `NaN` or `<= 0.0` for thresholds to use defaults (`5e-8`, `1e-5`).
 */
int32_t plotato_add_manhattan(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *const *chroms,
    const double *positions,
    const double *pvalues,
    size_t n,
    double genome_wide_p,
    double suggestive_p
);

/** Plot a mirrored two-trait GWAS Miami plot on `ax_idx`. */
int32_t plotato_add_miami(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *const *chroms_top,
    const double *pos_top,
    const double *p_top,
    const char *const *labels_top,
    size_t n_top,
    const char *const *chroms_bottom,
    const double *pos_bottom,
    const double *p_bottom,
    const char *const *labels_bottom,
    size_t n_bottom,
    double genome_wide_p,
    double suggestive_p,
    const char *top_label,
    const char *bottom_label
);

/**
 * Plot an scRNA-seq marker dot plot on `ax_idx`.
 *
 * `pct_expressed` and `mean_expr` are row-major `(n_groups x n_genes)` arrays.
 */
int32_t plotato_add_scrna_dotplot(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *const *groups,
    size_t n_groups,
    const char *const *genes,
    size_t n_genes,
    const double *pct_expressed,
    const double *mean_expr,
    const char *cmap,
    double vmin,
    double vmax,
    double min_dot_size,
    double max_dot_size,
    int32_t show_grid,
    double gene_label_rotation
);

/** Plot the intersection-size bar panel of an UpSet diagram on `ax_idx`. */
int32_t plotato_add_upset_bars(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *const *set_names,
    size_t n_sets,
    const uint64_t *masks,
    size_t n_items,
    const char *sort_by,
    size_t min_count,
    size_t max_intersections,
    int32_t show_counts
);

/** Plot the membership dot-matrix panel of an UpSet diagram on `ax_idx`. */
int32_t plotato_add_upset_matrix(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *const *set_names,
    size_t n_sets,
    const uint64_t *masks,
    size_t n_items,
    const char *sort_by,
    size_t min_count,
    size_t max_intersections,
    int32_t show_counts
);

/** Plot the horizontal per-set totals panel of an UpSet diagram on `ax_idx`. */
int32_t plotato_add_upset_set_sizes(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *const *set_names,
    size_t n_sets,
    const uint64_t *masks,
    size_t n_items,
    const char *sort_by,
    size_t min_count,
    size_t max_intersections,
    int32_t show_counts
);

/** Populate all three UpSet panels across `(ax_bars, ax_matrix, ax_set_sizes)` in one call. */
int32_t plotato_add_upset(
    PlotatoFigure *fig,
    uint32_t ax_bars,
    uint32_t ax_matrix,
    uint32_t ax_set_sizes,
    const char *const *set_names,
    size_t n_sets,
    const uint64_t *masks,
    size_t n_items,
    const char *sort_by,
    size_t min_count,
    size_t max_intersections,
    int32_t show_counts
);

/** Plot a gene structure / Sashimi exon-intron track from a JSON specification on `ax_idx`. */
int32_t plotato_add_gene_track(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *spec_json
);

/**
 * Parse a Newick string and render a phylogenetic tree (`"rectangular"`, `"slanted"`,
 * or `"circular"`) onto `ax_idx`.
 */
int32_t plotato_add_phylo_tree(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *newick,
    const char *layout,
    int32_t use_branch_lengths,
    int32_t show_support
);

/**
 * Plot a Shannon sequence logo from a row-major `(n_positions x K)` PWM onto `ax_idx`.
 *
 * `alphabet` may be `"dna"`, `"rna"`, or `"protein"` (defaults to `"dna"`).
 */
int32_t plotato_add_seqlogo(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *pwm,
    size_t n_positions,
    const char *alphabet,
    size_t sample_size
);

/**
 * Plot an oncology RECIST waterfall chart of best tumor-size change on `ax_idx`.
 *
 * `responses` may be `NULL` (auto-inferred from `change_pct`) or an array of `n` strings.
 */
int32_t plotato_add_waterfall(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *const *patient_ids,
    const double *change_pct,
    const char *const *responses,
    size_t n,
    int32_t sort_descending,
    double pd_threshold,
    double pr_threshold,
    int32_t show_thresholds,
    int32_t show_legend
);

/** Plot a clinical swimmer lane timeline from a JSON specification on `ax_idx`. */
int32_t plotato_add_swimmer(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *spec_json
);

/** Plot a genomic OncoPrint alteration matrix from a JSON specification on `ax_idx`. */
int32_t plotato_add_oncoprint(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *spec_json
);

/** Plot a protein backbone Ramachandran `(phi, psi)` torsion-angle diagram on `ax_idx`. */
int32_t plotato_add_ramachandran(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *phi,
    const double *psi,
    const char *const *labels,
    size_t n,
    int32_t show_crosshairs,
    int32_t show_region_labels,
    int32_t label_outliers,
    int32_t show_legend
);

/**
 * Plot a circular Circos chromosome ideogram with tracks and synteny ribbons
 * from a JSON specification on `ax_idx`.
 */
int32_t plotato_add_circos_ideogram(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *spec_json
);

/** Plot flow cytometry events `(x, y)` with a polygon gate `(gate_x, gate_y)` on `ax_idx`. */
int32_t plotato_add_cytometry_gate(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *x,
    const double *y,
    size_t n,
    const double *gate_x,
    const double *gate_y,
    size_t n_gate,
    const char *gate_name,
    const char *plot_mode,
    int32_t x_logicle,
    int32_t y_logicle,
    int32_t transform_gate_vertices,
    int32_t show_counts,
    int32_t show_legend,
    const char *gate_color
);

/**
 * Apply a curated publication journal layout preset (`"nature"`, `"science"`, `"pnas"`,
 * `"ieee"`, `"aps"`, `"cell"`, `"lancet"`, `"nejm"`) to `fig`.
 *
 * Sets exact physical width (from `columns`, e.g. `1.0`, `1.5`, `2.0`), height,
 * print DPI (`300.0`), and journal typography/stroke theme.
 * Pass `aspect == 0.0` or `NaN` to use the preset's default aspect scaled to the grid.
 */
int32_t plotato_apply_journal_preset(
    PlotatoFigure *fig,
    const char *name,
    double columns,
    double aspect
);

/**
 * Place non-overlapping point labels `(x, y, labels)` on subplot `ax_idx` using
 * Plotato's deterministic bounding-box collision-avoidance solver.
 *
 * Pass `obstacle_x = NULL, obstacle_y = NULL, n_obstacles = 0` to automatically
 * collect obstacle points from existing series on `ax_idx`.
 * Pass negative or `NaN` numeric options (or `max_iter == 0`) to use defaults.
 */
int32_t plotato_add_adjusted_labels(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const double *x,
    const double *y,
    const char *const *labels,
    size_t n,
    const double *obstacle_x,
    const double *obstacle_y,
    size_t n_obstacles,
    double pad_pt,
    double point_pad_pt,
    size_t max_iter,
    int32_t draw_arrows,
    const char *arrow_color,
    double arrow_width,
    double min_arrow_len_pt,
    double font_size,
    const char *text_color,
    int32_t bold,
    int32_t clamp_to_box
);

/**
 * Compose `n` figures horizontally (`figs[0] | figs[1] | ...`), non-destructively.
 *
 * Any `NULL` entry in `figs` acts as an empty spacer cell.
 * Pass `width_ratios = NULL` for default proportional widths, or `n` finite
 * positive `double`s. Returns `NULL` on error.
 */
PlotatoFigure *plotato_compose_h(
    const PlotatoFigure *const *figs,
    size_t n,
    const double *width_ratios
);

/**
 * Compose `n` figures vertically (`figs[0] / figs[1] / ...`), non-destructively.
 *
 * Any `NULL` entry in `figs` acts as an empty spacer cell.
 * Pass `height_ratios = NULL` for default proportional heights, or `n` finite
 * positive `double`s. Returns `NULL` on error.
 */
PlotatoFigure *plotato_compose_v(
    const PlotatoFigure *const *figs,
    size_t n,
    const double *height_ratios
);

/**
 * Compose an `nrows x ncols` row-major grid of figures non-destructively.
 *
 * Any `NULL` entry in `figs` acts as an empty spacer cell.
 * Pass `NULL` for optional `width_ratios` (`ncols` elements), `height_ratios`
 * (`nrows` elements), `abc_style` (e.g. `"(a)"`), `suptitle`, or
 * `collect_legends_side` (`"top"`, `"bottom"`, `"left"`, `"right"`).
 * Returns `NULL` on error.
 */
PlotatoFigure *plotato_compose_grid(
    const PlotatoFigure *const *figs,
    size_t nrows,
    size_t ncols,
    const double *width_ratios,
    const double *height_ratios,
    const char *abc_style,
    const char *suptitle,
    const char *collect_legends_side
);

/**
 * Return the 0-based axes ID covering 0-based grid cell `(row, col)` (including
 * spanning cells), or `-1` if `fig` is `NULL`, out of bounds, or an empty spacer.
 */
int32_t plotato_figure_axes_at_cell(
    const PlotatoFigure *fig,
    uint32_t row,
    uint32_t col
);

/**
 * Aggregate and shade a 2D point cloud `(x, y)` (with optional `values`) onto subplot `axes_id`.
 *
 * Pass `NULL` for `values`, `agg`, `how`, or `cmap` to use defaults (`count`, `eq_hist`, `viridis`).
 * Pass `0` for `nx` or `ny` to use default resolution (`600 x 400`).
 */
int32_t plotato_add_datashade_points(
    PlotatoFigure *fig,
    size_t axes_id,
    const double *x,
    const double *y,
    const double *values,
    size_t n,
    size_t nx,
    size_t ny,
    const char *agg,
    const char *how,
    const char *cmap,
    size_t spread_px,
    bool dynspread,
    double alpha
);

/**
 * Aggregate and shade 2D polylines `(x, y)` (splitting cleanly on `NaN`/`Inf`) onto subplot `axes_id`.
 *
 * Pass `NULL` for `values`, `agg`, `how`, or `cmap` to use defaults (`count`, `eq_hist`, `viridis`).
 * Pass `0` for `nx` or `ny` to use default resolution (`600 x 400`).
 */
int32_t plotato_add_datashade_lines(
    PlotatoFigure *fig,
    size_t axes_id,
    const double *x,
    const double *y,
    const double *values,
    size_t n,
    size_t nx,
    size_t ny,
    const char *agg,
    const char *how,
    const char *cmap,
    size_t spread_px,
    bool dynspread,
    double alpha
);

/**
 * Aggregate and shade a categorical 2D point cloud `(x, y, categories)` with per-category
 * color strings (`colors[0..n_colors]`, e.g. `"red"`, `"#0082c8"`, `"C0"`) onto subplot `axes_id`.
 *
 * Pass `NULL` for `how` to use default `"eq_hist"`. Pass `0` for `nx` or `ny` to use `600 x 400`.
 */
int32_t plotato_add_datashade_categorical(
    PlotatoFigure *fig,
    size_t axes_id,
    const double *x,
    const double *y,
    const uint32_t *categories,
    size_t n,
    const char *const *colors,
    size_t n_colors,
    size_t nx,
    size_t ny,
    const char *how,
    size_t spread_px,
    bool dynspread,
    double alpha
);

/** Render `fig` to publication vector SVG (UTF-8). */
PlotatoBuffer plotato_render_svg(const PlotatoFigure *fig);

/**
 * Render `fig` to RGBA8 PNG bytes at `dpi` via `wgpu`.
 *
 * Pass `dpi == 0.0` to use the figure's configured DPI.
 */
PlotatoBuffer plotato_render_png(const PlotatoFigure *fig, double dpi);

/**
 * Render `fig` to RGBA8 PNG bytes at `dpi` via the pure-Rust CPU rasterizer,
 * without initializing a GPU context.
 *
 * Pass `dpi == 0.0` to use the figure's configured DPI.
 */
PlotatoBuffer plotato_render_png_cpu(const PlotatoFigure *fig, double dpi);

/**
 * Render `fig` to publication lossless TIFF bytes at `dpi` via `wgpu` with automatic
 * fallback to the pure-Rust CPU rasterizer.
 *
 * Pass `dpi == 0.0` to use the figure's configured DPI.
 * Pass `compression == NULL` for `"lzw"` (default), or `"deflate"` / `"none"`.
 * Set `include_alpha` to `false` for 3-channel RGB8 journal submission TIFFs or `true` for RGBA8.
 */
PlotatoBuffer plotato_render_tiff(
    const PlotatoFigure *fig,
    double dpi,
    const char *compression,
    bool include_alpha
);

/**
 * Render `fig` to publication lossless TIFF bytes at `dpi` via the pure-Rust CPU
 * rasterizer, without initializing a GPU context.
 *
 * Pass `dpi == 0.0` to use the figure's configured DPI.
 * Pass `compression == NULL` for `"lzw"` (default), or `"deflate"` / `"none"`.
 * Set `include_alpha` to `false` for 3-channel RGB8 journal submission TIFFs or `true` for RGBA8.
 */
PlotatoBuffer plotato_render_tiff_cpu(
    const PlotatoFigure *fig,
    double dpi,
    const char *compression,
    bool include_alpha
);

/** Render `fig` to publication vector PDF bytes. */
PlotatoBuffer plotato_render_pdf(const PlotatoFigure *fig);

/** Render `fig` to a standalone interactive HTML5 document (UTF-8). */
PlotatoBuffer plotato_render_html(const PlotatoFigure *fig);

/**
 * Render `fig` to a self-contained, collision-free embeddable HTML fragment
 * (UTF-8, without `<!doctype html>`/`<html>`/`<body>`).
 */
PlotatoBuffer plotato_render_embed_html(const PlotatoFigure *fig);

/** Release a `PlotatoBuffer` returned by Plotato. Safe no-op on empty/null buffers. */
void plotato_free_buffer(PlotatoBuffer buf);

/** CVD type discriminators for `plotato_figure_to_cvd_png` and `plotato_simulate_cvd_rgb`. */
#define PLOTATO_CVD_PROTANOPIA    0
#define PLOTATO_CVD_DEUTERANOPIA  1
#define PLOTATO_CVD_TRITANOPIA    2
#define PLOTATO_CVD_ACHROMATOPSIA 3

/**
 * Lint `fig` with Plotato's pure-Rust publication & accessibility linter and return a
 * newly allocated NUL-terminated UTF-8 JSON `CheckReport`, or `NULL` on error.
 *
 * Pass `journal = NULL` for general publication checks.
 * Pass `min_font_pt == 0.0` or `NaN` to use the journal/default minimum font size.
 * Release with `plotato_string_free()`.
 */
char *plotato_figure_check_json(
    const PlotatoFigure *fig,
    const char *journal,
    bool check_cvd,
    double min_font_pt
);

/** Release a NUL-terminated string returned by `plotato_figure_check_json()`. Safe no-op on `NULL`. */
void plotato_string_free(char *s);

/**
 * Render `fig` at `dpi` (`0.0` uses figure DPI) via the CPU rasterizer and apply
 * physiologically accurate CVD simulation (`cvd_type` in `0..=3`, `severity` in `[0.0, 1.0]`).
 *
 * Writes PNG byte length to `*out_len` and returns heap-allocated PNG bytes, or `NULL` on error.
 * Release with `plotato_bytes_free(ptr, out_len)`.
 */
uint8_t *plotato_figure_to_cvd_png(
    const PlotatoFigure *fig,
    int32_t cvd_type,
    double severity,
    double dpi,
    size_t *out_len
);

/** Release a byte buffer returned by `plotato_figure_to_cvd_png()`. Safe no-op on `NULL` or `len == 0`. */
void plotato_bytes_free(uint8_t *ptr, size_t len);

/**
 * Simulate Color Vision Deficiency on a single sRGB `(r, g, b)` color.
 *
 * `cvd_type`: `0=protanopia`, `1=deuteranopia`, `2=tritanopia`, `3=achromatopsia`.
 * `severity`: finite value in `[0.0, 1.0]`.
 * Returns `0` on success, `-1` on error.
 */
int32_t plotato_simulate_cvd_rgb(
    uint8_t r,
    uint8_t g,
    uint8_t b,
    int32_t cvd_type,
    double severity,
    uint8_t *out_r,
    uint8_t *out_g,
    uint8_t *out_b
);

/* ── Streaming telemetry ring buffers ────────────────────────────────────── */

/**
 * Register a fixed-capacity single-channel streaming telemetry line on subplot `ax_idx`.
 *
 * Pass `window_width <= 0.0` or `NaN` to disable fixed sliding-window clipping.
 * Pass `label`, `color`, or `downsample` as `NULL` for defaults (`"minmax"`).
 * Pass `linewidth <= 0.0` or `NaN` for theme default line width, and `max_points = 0`
 * for the default downsampling budget (`2048`).
 * Returns a non-zero `stream_id` on success, or `0` on error.
 */
uint64_t plotato_add_stream_line(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    size_t capacity,
    double window_width,
    const char *label,
    const char *color,
    double linewidth,
    const char *downsample,
    size_t max_points
);

/**
 * Push a single `(x, y)` sample into `stream_id` with zero heap allocation.
 * Returns `0` on success, `-1` on error.
 */
int32_t plotato_stream_push(
    PlotatoFigure *fig,
    uint64_t stream_id,
    double x,
    double y
);

/**
 * Push `n` `(xs[i], ys[i])` samples into `stream_id`.
 * Returns `0` on success, `-1` on error.
 */
int32_t plotato_stream_push_batch(
    PlotatoFigure *fig,
    uint64_t stream_id,
    const double *xs,
    const double *ys,
    size_t n
);

/**
 * Clear all buffered telemetry samples for `stream_id` while retaining ring-buffer capacity.
 * Returns `0` on success, `-1` on error.
 */
int32_t plotato_stream_clear(
    PlotatoFigure *fig,
    uint64_t stream_id
);

/**
 * Sync all dirty streams into `fig`'s scene graph in-place.
 *
 * Pass `target_points = 0` to use each stream's configured downsampling budget.
 * Returns `1` if any axes bounds changed (layout dirty), `0` if synced without layout
 * change, or `-1` on error.
 */
int32_t plotato_stream_sync(
    PlotatoFigure *fig,
    size_t target_points
);

/**
 * Sync all dirty streams into `fig` and return a UTF-8 JSON `StreamDeltaBatch` payload
 * for live desktop viewers and browser embed telemetry.
 *
 * Pass `target_points = 0` to use each stream's configured downsampling budget.
 * Release the returned buffer with `plotato_free_buffer`.
 */
PlotatoBuffer plotato_stream_frame_delta_json(
    PlotatoFigure *fig,
    size_t target_points
);

/* ---------------------------------------------------------------------------
 * Declarative Grammar & FacetGrid (shared Rust engine across C99/Julia/Python)
 * --------------------------------------------------------------------------- */

/**
 * Typed columnar buffer passed to `plotato_grammar_build_figure()` and
 * `plotato_render_grammar_spec()`.
 *
 * `kind`:
 *   0 = float64 (`f64_data`)
 *   1 = int64   (`i64_data`)
 *   2 = utf8    (`str_data`, NULL element marks missing)
 *   3 = bool    (`bool_data`, 0 = false, nonzero = true)
 *
 * `valid_mask` is optional (NULL = all valid; 0 byte = missing, nonzero = valid).
 */
typedef struct PlotatoGrammarColumn {
    const char *name;
    int32_t kind;
    size_t len;
    const double *f64_data;
    const int64_t *i64_data;
    const char *const *str_data;
    const uint8_t *bool_data;
    const uint8_t *valid_mask;
} PlotatoGrammarColumn;

/**
 * Compile a declarative grammar JSON specification and optional columnar buffers
 * into a `PlotatoFigure *`.
 *
 * Pass `columns = NULL, n_columns = 0` when `spec_json` embeds an inline `"data"` object.
 * Release the returned handle with `plotato_figure_free()`. Returns `NULL` on error.
 */
PlotatoFigure *plotato_grammar_build_figure(
    const char *spec_json,
    const PlotatoGrammarColumn *columns,
    size_t n_columns
);

/**
 * Compile and render a declarative grammar JSON specification and optional columnar
 * buffers directly to `"svg"`, `"pdf"`, `"png"`, `"png_cpu"`, `"html"`, `"embed_html"`,
 * or `"json"` (default `"svg"` when `format == NULL`).
 *
 * Pass `dpi == 0.0` to use the figure's configured DPI.
 * Release the returned buffer with `plotato_free_buffer()`.
 */
PlotatoBuffer plotato_render_grammar_spec(
    const char *spec_json,
    const PlotatoGrammarColumn *columns,
    size_t n_columns,
    const char *format,
    double dpi
);

/* ---------------------------------------------------------------------------
 * Declarative Interactive Controls, Links, Brushes & Keyframe Tracks
 * --------------------------------------------------------------------------- */

/**
 * Add a declarative slider control to `fig`'s `InteractiveSpec`.
 *
 * Pass `play_fps <= 0.0` or `NaN` to disable playback transport.
 * Pass `bindings_json = NULL` or `""` for no bindings, or a JSON array of `ControlBinding`.
 * Returns `0` on success, `-1` on error.
 */
int32_t plotato_add_slider(
    PlotatoFigure *fig,
    const char *id,
    const char *label,
    double min,
    double max,
    double step,
    double value,
    double play_fps,
    const char *bindings_json
);

/**
 * Add a declarative boolean toggle control to `fig`'s `InteractiveSpec`.
 *
 * `value` is nonzero for true, `0` for false.
 * Pass `bindings_json = NULL` or `""` for no bindings.
 * Returns `0` on success, `-1` on error.
 */
int32_t plotato_add_toggle(
    PlotatoFigure *fig,
    const char *id,
    const char *label,
    int32_t value,
    const char *bindings_json
);

/**
 * Add a declarative dropdown selector control to `fig`'s `InteractiveSpec`.
 *
 * `options_json` is a JSON array of strings or `{"value", "label"}` objects.
 * Pass `selected = NULL` or `""` to default to the first option.
 * Returns `0` on success, `-1` on error.
 */
int32_t plotato_add_dropdown(
    PlotatoFigure *fig,
    const char *id,
    const char *label,
    const char *options_json,
    const char *selected,
    const char *bindings_json
);

/**
 * Register a precomputed `KeyframeTrackSpec` from UTF-8 JSON on `fig`.
 * Returns `0` on success, `-1` on error.
 */
int32_t plotato_add_keyframes(
    PlotatoFigure *fig,
    const char *track_json
);

/**
 * Link interactive 2D pan/zoom across `axes_ids[0..n_axes]`.
 *
 * Pass `id = NULL` or `""` to auto-generate a unique link group id.
 * Returns `0` on success, `-1` on error.
 */
int32_t plotato_link_axes(
    PlotatoFigure *fig,
    const char *id,
    const uint32_t *axes_ids,
    size_t n_axes,
    int32_t link_x,
    int32_t link_y
);

/**
 * Link interactive 3D / Globe3D camera orbits across `axes_ids[0..n_axes]`.
 *
 * Pass `id = NULL` or `""` to auto-generate a unique camera link group id.
 * Returns `0` on success, `-1` on error.
 */
int32_t plotato_link_cameras(
    PlotatoFigure *fig,
    const char *id,
    const uint32_t *axes_ids,
    size_t n_axes,
    int32_t sync_distance,
    int32_t sync_fov
);

/**
 * Attach a declarative box/lasso selection brush to `fig`.
 *
 * Pass `axes_ids = NULL, n_axes = 0` to apply across all 2D/Geo/WCS subplots.
 * `default_mode` accepts `"box"` or `"lasso"` (`NULL`/empty defaults to `"box"`).
 * Pass `unselected_alpha < 0.0` or `NaN` for the default (`0.20`).
 * Returns `0` on success, `-1` on error.
 */
int32_t plotato_enable_brush(
    PlotatoFigure *fig,
    const char *id,
    const uint32_t *axes_ids,
    size_t n_axes,
    const char *default_mode,
    int32_t linked,
    double unselected_alpha
);

/**
 * Set or replace `fig`'s full `InteractiveSpec` from UTF-8 JSON (or clear on `NULL`/`"null"`).
 * Returns `0` on success, `-1` on error.
 */
int32_t plotato_set_interactive_json(
    PlotatoFigure *fig,
    const char *interactive_json
);

/**
 * Serialize `fig`'s `InteractiveSpec` to UTF-8 JSON (or `"null"` when none is attached).
 * Release the returned buffer with `plotato_free_buffer()`.
 */
PlotatoBuffer plotato_get_interactive_json(
    const PlotatoFigure *fig
);

/**
 * Attach a 3D or multidimensional LayerSpec decoded from UTF-8 metadata and
 * named raw little-endian byte buffers onto `axes_id`.
 *
 * Large numeric arrays cross as binary buffers and never pass through JSON.
 *
 * @param fig Target figure handle created by `plotato_figure_new`.
 * @param axes_id Zero-based target axes identifier within `fig`.
 * @param meta_json NUL-terminated UTF-8 JSON object containing layer metadata and `"kind"`.
 * @param buffer_names Array of `n_buffers` NUL-terminated UTF-8 buffer names.
 * @param buffer_ptrs Array of `n_buffers` pointers to raw little-endian payload bytes.
 * @param buffer_lens Array of `n_buffers` byte lengths corresponding to `buffer_ptrs`.
 * @param n_buffers Number of binary buffers supplied in the parallel arrays.
 * @return `0` on success, or `-1` on validation/decoding error.
 */
int32_t plotato_add_layer(
    PlotatoFigure *fig,
    uint32_t axes_id,
    const char *meta_json,
    const char *const *buffer_names,
    const uint8_t *const *buffer_ptrs,
    const size_t *buffer_lens,
    size_t n_buffers
);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* PLOTATO_H */
