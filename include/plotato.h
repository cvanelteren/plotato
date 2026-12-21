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

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* PLOTATO_H */
