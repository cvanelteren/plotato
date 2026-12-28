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
    /** Heap-allocated byte buffer owned by Plotato (release via `plotato_free_buffer()`). */
    uint8_t *ptr;
    /** Exact payload length in bytes (excluding any trailing NUL terminator for UTF-8 outputs). */
    size_t len;
    /** Allocated buffer capacity in bytes. */
    size_t cap;
} PlotatoBuffer;

/** Optional styling overrides for `plotato_add_line_styled()`. All fields are nullable/zero-init safe. */
typedef struct PlotatoLineOpts {
    /** Optional NUL-terminated UTF-8 line style (`"solid"`, `"dashed"`, `"dotted"`, `"dashdot"`; `NULL` for solid). */
    const char *linestyle;
    /** Optional NUL-terminated UTF-8 marker symbol (e.g. `"o"`, `"s"`, `"^"`; `NULL` for no markers). */
    const char *marker;
    /** Opacity in `(0.0, 1.0]`; `<= 0.0` or `NaN` defaults to `1.0`. */
    double alpha;
    /** Optional NUL-terminated UTF-8 step mode (`"pre"`, `"mid"`, `"post"`; `NULL` for straight segments). */
    const char *step;
} PlotatoLineOpts;

/** Optional styling overrides for `plotato_add_scatter_styled()`. All fields are nullable/zero-init safe. */
typedef struct PlotatoScatterOpts {
    /** Optional NUL-terminated UTF-8 marker symbol (e.g. `"o"`, `"s"`, `"^"`; `NULL` for circle). */
    const char *marker;
    /** Opacity in `(0.0, 1.0]`; `<= 0.0` or `NaN` defaults to `1.0`. */
    double alpha;
    /** Optional borrowed array of `n` scalar values mapped through `cmap` (`NULL` for uniform color). */
    const double *c_values;
    /** Optional NUL-terminated UTF-8 colormap name used when `c_values` is non-NULL (`NULL` for theme default). */
    const char *cmap;
} PlotatoScatterOpts;

/** Optional styling overrides for `plotato_add_bar_styled()`. All fields are nullable/zero-init safe. */
typedef struct PlotatoBarOpts {
    /** Non-zero for horizontal bars (`barh`); `0` for vertical bars. */
    int32_t horizontal;
    /** Optional borrowed array of `n` baseline offsets (`NULL` starts every bar at `0.0`). */
    const double *bottoms;
    /** Optional NUL-terminated UTF-8 hatch pattern (`"/"`, `"\\"`, `"x"`, `"+"`, etc.; `NULL` for none). */
    const char *hatch;
    /** Optional borrowed array of `n` NUL-terminated UTF-8 category tick labels (`NULL` for numeric ticks). */
    const char *const *category_labels;
} PlotatoBarOpts;

/**
 * Optional styling overrides for `plotato_add_heatmap_styled()`.
 *
 * Pass `NaN` for `vmin`/`vmax` to auto-scale from the data range.
 * Pass `has_extent != 0` to apply `extent = { xmin, xmax, ymin, ymax }`.
 */
typedef struct PlotatoHeatmapOpts {
    /** Lower color-scale bound (`NaN` auto-scales from finite data minimum). */
    double vmin;
    /** Upper color-scale bound (`NaN` auto-scales from finite data maximum). */
    double vmax;
    /** Non-zero to position the raster over `extent`; `0` uses pixel index coordinates. */
    int32_t has_extent;
    /** Data-space bounding box `{ xmin, xmax, ymin, ymax }` applied when `has_extent != 0`. */
    double extent[4];
    /** Non-zero places row `0` at the bottom (`origin="lower"`); `0` places row `0` at the top. */
    int32_t origin_lower;
    /** Optional NUL-terminated UTF-8 resampling mode (`"nearest"` or `"bilinear"`; `NULL` for nearest). */
    const char *interpolation;
} PlotatoHeatmapOpts;

/**
 * Return the most recent error message for the calling thread as a borrowed
 * NUL-terminated UTF-8 string, or `NULL` if the previous call succeeded.
 *
 * @return Borrowed NUL-terminated UTF-8 error message valid until the next Plotato
 *   call on the same thread, or `NULL` when no error is recorded. Do not free.
 */
const char *plotato_last_error(void);

/**
 * Create a new `nrows x ncols` figure.
 *
 * Pass `width_in <= 0.0` and `height_in <= 0.0` for automatic UltraPlot sizing.
 * Pass `dpi == 0.0` to use the default DPI (`150.0`).
 *
 * @param nrows Number of subplot rows (`>= 1`).
 * @param ncols Number of subplot columns (`>= 1`).
 * @param width_in Figure width in inches (`<= 0.0` selects automatic width).
 * @param height_in Figure height in inches (`<= 0.0` selects automatic height).
 * @param dpi Output raster resolution in dots per inch (`0.0` defaults to `150.0`).
 * @return Newly allocated opaque `PlotatoFigure *` owned by the caller (release via
 *   `plotato_figure_free()`), or `NULL` on error (inspect `plotato_last_error()`).
 */
PlotatoFigure *plotato_figure_new(
    uint32_t nrows,
    uint32_t ncols,
    double width_in,
    double height_in,
    double dpi
);

/**
 * Deserialize a figure from a NUL-terminated UTF-8 `FigureSpec` JSON string.
 *
 * @param json_utf8 Borrowed non-NULL NUL-terminated UTF-8 JSON document encoding a `FigureSpec`.
 * @return Newly allocated `PlotatoFigure *` owned by the caller (release via
 *   `plotato_figure_free()`), or `NULL` on parse/validation error.
 */
PlotatoFigure *plotato_figure_from_json(const char *json_utf8);

/**
 * Serialize a figure to pretty-printed UTF-8 JSON.
 *
 * @param fig Borrowed non-NULL figure handle to serialize.
 * @return Owned `PlotatoBuffer` containing UTF-8 JSON (NUL-terminated at `ptr[len]`,
 *   release via `plotato_free_buffer()`), or `{ NULL, 0, 0 }` on error.
 */
PlotatoBuffer plotato_figure_to_json(const PlotatoFigure *fig);

/**
 * Atomically apply an RFC 6902 JSON Patch string (NUL-terminated UTF-8) to `fig`.
 *
 * @param fig Non-NULL mutable figure handle to patch in place.
 * @param patch_json Borrowed non-NULL NUL-terminated UTF-8 RFC 6902 JSON Patch array.
 * @return `0` on success, or `-1` on error (leaving `fig` completely untouched).
 */
int32_t plotato_figure_apply_patch(PlotatoFigure *fig, const char *patch_json);

/**
 * Free a figure handle. Passing `NULL` is a safe no-op.
 *
 * @param fig Nullable figure handle previously returned by Plotato; invalid after return.
 */
void plotato_figure_free(PlotatoFigure *fig);

/**
 * Set the active figure theme by name (`"light"`, `"dark"`, `"paper"`,
 * `"presentation"`, `"ultraplot"`, `"publication"`, `"nature"`,
 * `"nature_minimal"`, etc.).
 *
 * @param fig Non-NULL mutable figure handle.
 * @param theme_name Borrowed non-NULL NUL-terminated UTF-8 theme preset name.
 * @return `0` on success, or `-1` if `fig` is `NULL` or `theme_name` is unknown.
 */
int32_t plotato_set_theme(PlotatoFigure *fig, const char *theme_name);

/**
 * Set or clear the figure-level super-title.
 *
 * Passing `NULL` or `""` clears the suptitle.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param suptitle Optional borrowed NUL-terminated UTF-8 super-title (`NULL` or `""` clears it).
 * @return `0` on success, or `-1` on error.
 */
int32_t plotato_figure_set_suptitle(PlotatoFigure *fig, const char *suptitle);

/**
 * Set subplot horizontal (`wspace_pt`) and vertical (`hspace_pt`) spacing in points.
 *
 * Negative or `NaN` values leave the corresponding spacing unchanged.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param wspace_pt Horizontal inter-subplot gap in points (`< 0.0` or `NaN` leaves unchanged).
 * @param hspace_pt Vertical inter-subplot gap in points (`< 0.0` or `NaN` leaves unchanged).
 * @return `0` on success, or `-1` on error.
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
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param xmin Lower x-axis limit in data units (`NaN` leaves unchanged).
 * @param xmax Upper x-axis limit in data units (`NaN` leaves unchanged).
 * @param ymin Lower y-axis limit in data units (`NaN` leaves unchanged).
 * @param ymax Upper y-axis limit in data units (`NaN` leaves unchanged).
 * @return `0` on success, or `-1` on error.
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
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param xlo Lower x-spine clipping coordinate (`NaN` leaves unchanged).
 * @param xhi Upper x-spine clipping coordinate (`NaN` leaves unchanged).
 * @param ylo Lower y-spine clipping coordinate (`NaN` leaves unchanged).
 * @param yhi Upper y-spine clipping coordinate (`NaN` leaves unchanged).
 * @return `0` on success, or `-1` on error.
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
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param inbounds Non-zero to enable in-bounds autoscaling; `0` to disable.
 * @return `0` on success, or `-1` on error.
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
 * @param path Borrowed non-NULL NUL-terminated UTF-8 path to a `.ttf`, `.otf`, or `.ttc` font file.
 * @return Number of newly registered fonts (`1` if newly registered, `0` if already registered),
 *   or `-1` on error.
 */
int32_t plotato_register_font_file(const char *path);

/**
 * Recursively scan `dir` and register all `.ttf`, `.otf`, and `.ttc` font
 * files at runtime for all rendering backends.
 *
 * @param dir Borrowed non-NULL NUL-terminated UTF-8 path to a directory containing font files.
 * @return Number of newly registered font files (`>= 0`), or `-1` on error.
 */
int32_t plotato_register_font_dir(const char *dir);

/**
 * Set the x and/or y axis scale on subplot `ax_idx` (`"linear"`, `"log"`,
 * `"symlog"`, `"datetime"`, `"logit"`, `"asinh"`, etc.).
 *
 * Passing `NULL` or `""` leaves the corresponding axis scale unchanged.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param xscale Optional borrowed NUL-terminated UTF-8 x-axis scale name (`NULL`/empty leaves unchanged).
 * @param yscale Optional borrowed NUL-terminated UTF-8 y-axis scale name (`NULL`/empty leaves unchanged).
 * @return `0` on success, or `-1` on error.
 */
int32_t plotato_set_axes_scale(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *xscale,
    const char *yscale
);

/**
 * Enable (`visible != 0`) or disable (`visible == 0`) major gridlines on subplot `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param visible Non-zero to display major gridlines; `0` to hide them.
 * @return `0` on success, or `-1` on error.
 */
int32_t plotato_set_axes_grid(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    int32_t visible
);

/**
 * Configure a `DateTime` tick formatter on subplot `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param axis Target axis selector: `0` for x-axis, `1` for y-axis.
 * @param fmt Optional borrowed NUL-terminated UTF-8 `strftime` pattern (`NULL` or `""` uses adaptive format).
 * @param tz_offset_secs Fixed UTC timezone offset in seconds (e.g. `0` for UTC, `3600` for UTC+1).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param x Borrowed array of `n` horizontal coordinates (`NaN` inserts a pen-up break; non-NULL if `n > 0`).
 * @param y Borrowed array of `n` vertical values (non-NULL if `n > 0`).
 * @param n Number of `(x, y)` samples.
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL` or `""` omits legend entry).
 * @param color Optional borrowed NUL-terminated UTF-8 color string (`NULL` or `""` uses theme cycle).
 * @param linewidth Stroke width in points (`<= 0.0` uses theme default).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param x Borrowed array of `n` horizontal coordinates (non-NULL if `n > 0`).
 * @param y Borrowed array of `n` vertical values (non-NULL if `n > 0`).
 * @param n Number of `(x, y)` samples.
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL` or `""` omits legend entry).
 * @param color Optional borrowed NUL-terminated UTF-8 color string (`NULL` or `""` uses theme cycle).
 * @param linewidth Stroke width in points (`<= 0.0` uses theme default).
 * @param opts Optional borrowed pointer to `PlotatoLineOpts` (`NULL` uses defaults).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param x Borrowed array of `n` horizontal coordinates (non-NULL if `n > 0`).
 * @param y Borrowed array of `n` vertical coordinates (non-NULL if `n > 0`).
 * @param n Number of points.
 * @param size Marker area in square points (`<= 0.0` uses theme default).
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL` or `""` omits legend entry).
 * @param color Optional borrowed NUL-terminated UTF-8 color string (`NULL` or `""` uses theme cycle).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param x Borrowed array of `n` horizontal coordinates (non-NULL if `n > 0`).
 * @param y Borrowed array of `n` vertical coordinates (non-NULL if `n > 0`).
 * @param n Number of points.
 * @param size Marker area in square points (`<= 0.0` uses theme default).
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL` or `""` omits legend entry).
 * @param color Optional borrowed NUL-terminated UTF-8 color string (`NULL` or `""` uses theme cycle).
 * @param opts Optional borrowed pointer to `PlotatoScatterOpts` (`NULL` uses defaults; `opts->c_values`, if non-NULL, must have `n` elements).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param x Borrowed array of `n` bar center coordinates (non-NULL if `n > 0`).
 * @param h Borrowed array of `n` bar heights (non-NULL if `n > 0`).
 * @param n Number of bars.
 * @param width Bar width in data units (`<= 0.0` defaults to `0.8`).
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL` or `""` omits legend entry).
 * @param color Optional borrowed NUL-terminated UTF-8 fill color (`NULL` or `""` uses theme cycle).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param x Borrowed array of `n` bar center coordinates (non-NULL if `n > 0`).
 * @param h Borrowed array of `n` bar heights or horizontal lengths (non-NULL if `n > 0`).
 * @param n Number of bars.
 * @param width Bar thickness in data units (`<= 0.0` defaults to `0.8`).
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL` or `""` omits legend entry).
 * @param color Optional borrowed NUL-terminated UTF-8 fill color (`NULL` or `""` uses theme cycle).
 * @param opts Optional borrowed pointer to `PlotatoBarOpts` (`NULL` uses defaults).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param z Borrowed row-major array of `nrows * ncols` scalar values (non-NULL if non-empty).
 * @param nrows Number of grid rows.
 * @param ncols Number of grid columns.
 * @param cmap Optional borrowed NUL-terminated UTF-8 colormap name (`NULL`/empty uses theme sequential default).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param z Borrowed row-major array of `nrows * ncols` scalar values.
 * @param nrows Number of grid rows.
 * @param ncols Number of grid columns.
 * @param cmap Optional borrowed NUL-terminated UTF-8 colormap name (`NULL`/empty uses theme default).
 * @param opts Optional borrowed pointer to `PlotatoHeatmapOpts` (`NULL` uses auto bounds and nearest interpolation).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param values Borrowed array of `n` numeric observations (non-NULL if `n > 0`).
 * @param n Number of sample values.
 * @param bins Number of equal-width bins (`0` selects automatic binning).
 * @param density Non-zero to normalize bar areas to a probability density; `0` for raw counts.
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL` or `""` omits legend entry).
 * @param color Optional borrowed NUL-terminated UTF-8 fill color (`NULL` or `""` uses theme cycle).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param x Borrowed array of `n` horizontal coordinates (non-NULL if `n > 0`).
 * @param y Borrowed array of `n` vertical mean/central values (non-NULL if `n > 0`).
 * @param yerr Optional borrowed array of `n` symmetric vertical error half-widths (`NULL` omits whiskers).
 * @param n Number of data points.
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL` or `""` omits legend entry).
 * @param color Optional borrowed NUL-terminated UTF-8 stroke color (`NULL` or `""` uses theme cycle).
 * @param linewidth Stroke width in points (`<= 0.0` uses theme default).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param x Borrowed array of `n` horizontal coordinates (non-NULL if `n > 0`).
 * @param y1 Borrowed array of `n` upper or primary curve values (non-NULL if `n > 0`).
 * @param y2 Optional borrowed array of `n` lower curve values (`NULL` fills against `0.0`).
 * @param n Number of samples.
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL` or `""` omits legend entry).
 * @param color Optional borrowed NUL-terminated UTF-8 fill color (`NULL` or `""` uses theme cycle).
 * @param alpha Fill opacity in `(0.0, 1.0]` (`<= 0.0` defaults to `0.35`).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param x Borrowed array of `ncols` horizontal grid coordinates.
 * @param y Borrowed array of `nrows` vertical grid coordinates.
 * @param z Borrowed row-major array of `nrows * ncols` scalar field values.
 * @param nrows Number of grid rows.
 * @param ncols Number of grid columns.
 * @param levels Optional borrowed array of `n_levels` ascending contour levels (`NULL` auto-computes levels).
 * @param n_levels Number of explicit levels in `levels`, or requested auto-level count (`0` defaults to `8`).
 * @param filled Non-zero for filled contour bands (`contourf`); `0` for contour iso-lines (`contour`).
 * @param extend Optional borrowed NUL-terminated UTF-8 out-of-range extension mode (`"neither"`, `"min"`, `"max"`, `"both"`; `NULL`/empty defaults to `"neither"`).
 * @param cmap Optional borrowed NUL-terminated UTF-8 colormap name (`NULL`/empty uses theme sequential default).
 * @param alpha Contour opacity in `(0.0, 1.0]` (`<= 0.0` defaults to `1.0`).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param text Borrowed non-NULL NUL-terminated UTF-8 annotation text.
 * @param x Horizontal anchor coordinate in data space.
 * @param y Vertical anchor coordinate in data space.
 * @param fontsize Font size in points (`<= 0.0` uses theme default).
 * @param color Optional borrowed NUL-terminated UTF-8 text color (`NULL`/empty uses theme foreground).
 * @return `0` on success, or `-1` on error.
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
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param title Optional borrowed NUL-terminated UTF-8 subplot title (`NULL` unchanged, `""` clears).
 * @param xlabel Optional borrowed NUL-terminated UTF-8 x-axis label (`NULL` unchanged, `""` clears).
 * @param ylabel Optional borrowed NUL-terminated UTF-8 y-axis label (`NULL` unchanged, `""` clears).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param loc Optional borrowed NUL-terminated UTF-8 legend location (`"upper right"`, `"ur"`, `"outer top"`, etc.; `NULL`/empty defaults to `"upper right"`).
 * @return `0` on success, or `-1` on error.
 */
int32_t plotato_add_legend(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *loc
);

/**
 * Add a colorbar attached to subplot `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param side Optional borrowed NUL-terminated UTF-8 edge (`"right"`, `"left"`, `"top"`, `"bottom"`; `NULL`/empty defaults to `"right"`).
 * @param cmap Optional borrowed NUL-terminated UTF-8 colormap name (`NULL`/empty uses theme default).
 * @param vmin Lower scalar value mapped to the start of `cmap`.
 * @param vmax Upper scalar value mapped to the end of `cmap`.
 * @param label Optional borrowed NUL-terminated UTF-8 colorbar axis label (`NULL`/empty omits label).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param series_idx Zero-based series index on `ax_idx`, or `< 0` to bind to the most recent colormapped series.
 * @param side Optional borrowed NUL-terminated UTF-8 edge (`NULL`/empty defaults to `"right"`).
 * @param label Optional borrowed NUL-terminated UTF-8 colorbar axis label (`NULL`/empty omits label).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param axes_id Zero-based target subplot index.
 * @param scale Simplex sum scale (e.g. `1.0` or `100.0`; `<= 0.0` defaults to `1.0`).
 * @param nticks Number of tick intervals per simplex edge (`0` defaults to `5`).
 * @param tlabel Optional borrowed NUL-terminated UTF-8 top vertex label (`NULL`/empty omits label).
 * @param llabel Optional borrowed NUL-terminated UTF-8 bottom-left vertex label (`NULL`/empty omits label).
 * @param rlabel Optional borrowed NUL-terminated UTF-8 bottom-right vertex label (`NULL`/empty omits label).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param axes_id Zero-based target subplot index.
 * @param t Borrowed array of `len` top-vertex barycentric coordinates.
 * @param l Borrowed array of `len` left-vertex barycentric coordinates.
 * @param r Borrowed array of `len` right-vertex barycentric coordinates.
 * @param len Number of ternary points.
 * @param color Optional borrowed NUL-terminated UTF-8 marker color (`NULL`/empty uses theme cycle).
 * @param size Marker area in square points (`<= 0.0` uses theme default).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param axes_id Zero-based target subplot index.
 * @param x Lower-left x-coordinate of the card in axes/data space.
 * @param y Lower-left y-coordinate of the card in axes/data space.
 * @param w Card width.
 * @param h Card height.
 * @param title Optional borrowed NUL-terminated UTF-8 card header (`NULL`/empty omits header).
 * @param body Optional borrowed NUL-terminated UTF-8 card body text (`NULL`/empty omits body).
 * @param accent Optional borrowed NUL-terminated UTF-8 accent stripe color (`NULL`/empty uses theme accent).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param axes_id Zero-based target subplot index.
 * @param group_values Borrowed flat array concatenating all `n_groups` sample groups (total length `sum(group_lens)`).
 * @param group_lens Borrowed array of `n_groups` per-group sample counts.
 * @param group_labels Optional borrowed array of `n_groups` nullable NUL-terminated UTF-8 category names (`NULL` for default labels).
 * @param n_groups Number of sample groups.
 * @param max_width Maximum swarm spread width in category units (`<= 0.0` defaults to `0.72`).
 * @param marker_size Marker area in square points (`<= 0.0` defaults to `22.0`).
 * @param horizontal Non-zero for horizontal swarms (values on x, categories on y); `0` for vertical.
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param axes_id Zero-based target subplot index.
 * @param category_labels Optional borrowed array of `n_categories` nullable UTF-8 category labels (`NULL` for defaults).
 * @param n_categories Number of primary categories.
 * @param hue_labels Optional borrowed array of `n_hues` nullable UTF-8 hue subgroup labels (`NULL` for defaults).
 * @param n_hues Number of hue subgroups per category.
 * @param cell_values Borrowed flat array concatenating samples in hue-major order (`sum(cell_lens)` elements).
 * @param cell_lens Borrowed array of `n_hues * n_categories` cell sample counts (`cell_lens[h * n_categories + c]`).
 * @param group_width Total dodged group width in category units (`<= 0.0` defaults to `0.78`).
 * @param horizontal Non-zero for horizontal boxes; `0` for vertical boxes.
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param axes_id Zero-based target subplot index.
 * @param category_labels Optional borrowed array of `n_categories` nullable UTF-8 category labels (`NULL` for defaults).
 * @param n_categories Number of primary categories.
 * @param hue_labels Optional borrowed array of `n_hues` nullable UTF-8 hue subgroup labels (`NULL` for defaults).
 * @param n_hues Number of hue subgroups per category.
 * @param cell_values Borrowed flat array concatenating samples in hue-major order (`sum(cell_lens)` elements).
 * @param cell_lens Borrowed array of `n_hues * n_categories` cell sample counts (`cell_lens[h * n_categories + c]`).
 * @param group_width Total dodged group width in category units (`<= 0.0` defaults to `0.80`).
 * @param horizontal Non-zero for horizontal violins; `0` for vertical violins.
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param axes_id Zero-based target subplot index.
 * @param group_values Borrowed flat array concatenating all `n_groups` sample groups (`sum(group_lens)` elements).
 * @param group_lens Borrowed array of `n_groups` per-group sample counts.
 * @param group_labels Optional borrowed array of `n_groups` nullable UTF-8 group names (`NULL` for defaults).
 * @param n_groups Number of sample groups.
 * @param horizontal Non-zero for horizontal rainclouds; `0` for vertical.
 * @param width Half-KDE cloud width in category units (`<= 0.0` defaults to `0.38`).
 * @param show_box Non-zero to draw the compact quartile box layer.
 * @param show_means Non-zero to draw mean point markers.
 * @param show_rain Non-zero to draw the deterministic beeswarm sample points.
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param axes_id Zero-based target subplot index.
 * @param group_values Borrowed flat array concatenating all `n_groups` sample groups (`sum(group_lens)` elements).
 * @param group_lens Borrowed array of `n_groups` per-group sample counts.
 * @param group_labels Optional borrowed array of `n_groups` nullable UTF-8 group labels (`NULL` for defaults).
 * @param n_groups Number of distribution ridges.
 * @param overlap Vertical ridge overlap factor (`<= 0.0` defaults to `1.5`).
 * @param bandwidth Gaussian KDE bandwidth (`<= 0.0` uses automatic Silverman rule).
 * @param show_medians Non-zero to draw vertical median ticks on each ridge.
 * @param cmap Optional borrowed NUL-terminated UTF-8 colormap name (`NULL`/empty uses active theme cycle).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param axes_id Zero-based target subplot index.
 * @param labels Optional borrowed array of `len` nullable UTF-8 tile labels (`NULL` omits labels).
 * @param values Borrowed array of `len` strictly positive finite tile weights.
 * @param len Number of treemap tiles.
 * @param pad Fractional inter-tile padding (`< 0.0` defaults to `0.015`).
 * @param show_values Non-zero to append numeric weights beneath tile labels.
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param axes_id Zero-based target subplot index.
 * @param sources Borrowed array of `len` non-NULL NUL-terminated UTF-8 source node names.
 * @param targets Borrowed array of `len` non-NULL NUL-terminated UTF-8 target node names.
 * @param values Borrowed array of `len` positive finite flow magnitudes.
 * @param len Number of directed edges.
 * @param node_width Normalized node rectangle width (`<= 0.0` defaults to `0.035`).
 * @param node_pad Normalized vertical padding between nodes (`< 0.0` defaults to `0.04`).
 * @param flow_alpha Ribbon fill opacity in `(0.0, 1.0]` (`<= 0.0` defaults to `0.72`).
 * @param show_values Non-zero to append total flow quantities to node labels.
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param axes_id Zero-based target subplot index.
 * @param x Borrowed array of `nx` horizontal grid coordinates.
 * @param nx Number of x-grid columns.
 * @param y Borrowed array of `ny` vertical grid coordinates.
 * @param ny Number of y-grid rows.
 * @param u Borrowed row-major array of `ny * nx` horizontal vector components.
 * @param v Borrowed row-major array of `ny * nx` vertical vector components.
 * @param density Streamline seeding density (`<= 0.0` defaults to `1.2`).
 * @param cmap Optional borrowed NUL-terminated UTF-8 colormap name (`NULL`/empty uses theme cycle color).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param axes_id Zero-based target subplot index.
 * @param log2fc Borrowed array of `len` log2 fold-change values.
 * @param pvalues Borrowed array of `len` p-values in `(0, 1]`.
 * @param labels Optional borrowed array of `len` nullable UTF-8 gene/feature labels (`NULL` omits callouts).
 * @param len Number of features.
 * @param fc_thresh Absolute log2 fold-change threshold (`< 0.0` defaults to `1.0`).
 * @param p_thresh P-value significance threshold (`<= 0.0` defaults to `0.05`).
 * @param top_n_labels Maximum number of top significant features to annotate (`0` disables auto-labeling).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param axes_id Zero-based target subplot index.
 * @param labels Optional borrowed array of `len` nullable UTF-8 study names (`NULL` generates `"Study 1"`, ...).
 * @param estimates Borrowed array of `len` point effect estimates.
 * @param ci_low Borrowed array of `len` lower confidence interval bounds.
 * @param ci_high Borrowed array of `len` upper confidence interval bounds.
 * @param weights Optional borrowed array of `len` non-negative study weights (`NULL` computes inverse-variance weights).
 * @param len Number of studies.
 * @param null_value Reference vertical line coordinate (e.g. `0.0` for differences, `1.0` for ratios).
 * @param show_pooled Non-zero to append an automatic fixed-effect pooled summary diamond.
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param axes_id Zero-based target subplot index.
 * @param samples Borrowed array of `len` observed sample values.
 * @param len Number of sample observations.
 * @param show_ci Non-zero to draw the pointwise normal confidence envelope.
 * @param ci_level Confidence level in `(0.0, 1.0)` (`<= 0.0` defaults to `0.95`).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param axes_id Zero-based target subplot index.
 * @param m1 Borrowed array of `len` measurements from method 1.
 * @param m2 Borrowed array of `len` paired measurements from method 2.
 * @param len Number of paired measurements.
 * @param loa_sd Limits-of-agreement multiplier in standard deviations (`<= 0.0` defaults to `1.96`).
 * @param show_band Non-zero to shade the region between the upper and lower limits of agreement.
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param axes_id Zero-based target subplot index.
 * @param matrix Borrowed row-major `n * n` non-negative flow weight matrix.
 * @param n Number of nodes (matrix dimension).
 * @param labels Optional borrowed array of `n` nullable UTF-8 node labels (`NULL` defaults to `"N0"`, `"N1"`, ...).
 * @param gap_deg Angular separation between node arcs in degrees (`< 0.0` defaults to `1.2`).
 * @param alpha Chord ribbon fill opacity in `(0.0, 1.0]` (`<= 0.0` defaults to `0.52`).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param axes_id Zero-based target subplot index.
 * @param columns Borrowed array of `n_cols` (`>= 2`) non-NULL UTF-8 axis names.
 * @param n_cols Number of parallel coordinate axes (`>= 2`).
 * @param rows_flat Borrowed row-major `n_rows * n_cols` observation matrix.
 * @param n_rows Number of observation polylines.
 * @param group_ids Optional borrowed array of `n_rows` zero-based group indices (`NULL` puts all rows in group `0`).
 * @param group_labels Optional borrowed array of `n_groups` nullable UTF-8 group legend labels (`NULL` omits labels).
 * @param n_groups Number of distinct groups when `group_labels` is non-NULL.
 * @param normalize Non-zero to normalize each column independently to `[0, 1]`.
 * @param curved Non-zero to draw smooth cubic Catmull-Rom curves instead of polylines.
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param axes_id Zero-based target subplot index.
 * @param axes_labels Optional borrowed array of `n_axes` (`>= 3`) nullable UTF-8 spoke labels (`NULL` defaults to `"V0"`, `"V1"`, ...).
 * @param n_axes Number of radial spokes (`>= 3`).
 * @param series_labels Optional borrowed array of `n_series` nullable UTF-8 legend labels (`NULL` omits labels).
 * @param series_flat Borrowed row-major `n_series * n_axes` array of radial values.
 * @param n_series Number of plotted radar polygons.
 * @param n_rings Number of concentric grid rings (`0` defaults to `4`).
 * @param circular Non-zero for circular grid rings; `0` for polygonal rings.
 * @param fill_alpha Polygon interior opacity (`< 0.0` defaults to `0.24`; `0.0` draws outline only).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param x Borrowed array of `n` equilibrium x-coordinates.
 * @param y Borrowed array of `n` equilibrium y-coordinates.
 * @param stability_codes Borrowed array of `n` stability discriminators (`1` stable, `-1` unstable, `0` saddle/half-stable, `2` bifurcation).
 * @param labels Optional borrowed array of `n` nullable UTF-8 point annotations (`NULL` omits labels).
 * @param n Number of fixed points.
 * @param color Optional borrowed NUL-terminated UTF-8 marker color (`NULL`/empty uses theme ink color).
 * @param marker_size Marker area in square points (`<= 0.0` defaults to `48.0`).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param x Borrowed array of `n` bifurcation parameter values.
 * @param y Borrowed array of `n` equilibrium branch values.
 * @param stable_flags Borrowed array of `n` stability flags (non-zero = stable solid, `0` = unstable dashed).
 * @param n Number of branch samples.
 * @param color Optional borrowed NUL-terminated UTF-8 line color (`NULL`/empty uses theme cycle).
 * @param linewidth Branch stroke width in points (`<= 0.0` defaults to `2.0`).
 * @param mark_bifurcations Non-zero to highlight stability-flip points with bifurcation diamonds.
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param x Borrowed array of `n` trajectory x-coordinates (`NaN` splits disconnected orbits).
 * @param y Borrowed array of `n` trajectory y-coordinates.
 * @param n Number of trajectory vertices.
 * @param color Optional borrowed NUL-terminated UTF-8 stroke color (`NULL`/empty uses theme cycle).
 * @param linewidth Trajectory stroke width in points (`<= 0.0` defaults to `1.6`).
 * @param n_arrows Number of directional arrowheads distributed along arc length.
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL`/empty omits legend entry).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target geographic subplot index.
 * @param preset Borrowed non-NULL NUL-terminated UTF-8 preset name (`"physical"`, `"dark"`, `"minimal"`, `"voyager"`, `"ocean"`, `"blueprint"`, etc.).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target geographic subplot index.
 * @param codes Borrowed array of `n` non-NULL UTF-8 country identifiers (ISO-A3, ISO-A2, or canonical names).
 * @param values Borrowed array of `n` numeric values mapped to country fill colors.
 * @param n Number of country entries.
 * @param colormap Optional borrowed NUL-terminated UTF-8 colormap name (`NULL`/empty defaults to `"Viridis"`).
 * @param vmin Lower color-scale bound (`NaN` auto-scales from finite values).
 * @param vmax Upper color-scale bound (`NaN` auto-scales from finite values).
 * @param missing_color Optional borrowed NUL-terminated UTF-8 fill color for unmatched countries (`NULL`/empty uses theme default).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target geographic subplot index.
 * @param geojson Borrowed non-NULL NUL-terminated UTF-8 GeoJSON FeatureCollection string.
 * @param value_property Borrowed non-NULL NUL-terminated UTF-8 property key storing each feature's numeric value.
 * @param colormap Optional borrowed NUL-terminated UTF-8 colormap name (`NULL`/empty defaults to `"Viridis"`).
 * @param vmin Lower color-scale bound (`NaN` auto-scales from finite feature values).
 * @param vmax Upper color-scale bound (`NaN` auto-scales from finite feature values).
 * @param missing_color Optional borrowed NUL-terminated UTF-8 fill color for features missing `value_property` (`NULL`/empty uses theme default).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target geographic subplot index.
 * @param lon0 Start longitude in degrees.
 * @param lat0 Start latitude in degrees.
 * @param lon1 End longitude in degrees.
 * @param lat1 End latitude in degrees.
 * @param color Optional borrowed NUL-terminated UTF-8 stroke color (`NULL`/empty uses theme cycle).
 * @param linewidth Geodesic stroke width in points (`<= 0.0` defaults to `1.8`).
 * @param n_arrows Number of directional arrowheads along the arc (`0` disables arrowheads).
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL`/empty omits legend entry).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target geographic subplot index.
 * @param lons Borrowed array of `n` center longitudes in degrees.
 * @param lats Borrowed array of `n` center latitudes in degrees.
 * @param n Number of indicatrix circles.
 * @param radius_km Geodesic circle radius in kilometers.
 * @param color Optional borrowed NUL-terminated UTF-8 fill/stroke color (`NULL`/empty uses theme cycle).
 * @param alpha Fill opacity in `(0.0, 1.0]` (`<= 0.0` or `NaN` defaults to `0.38`).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target geographic subplot index.
 * @param x_frac Horizontal anchor in axes-fraction coordinates `[0.0, 1.0]`.
 * @param y_frac Vertical anchor in axes-fraction coordinates `[0.0, 1.0]`.
 * @param size_frac Arrow height as a fraction of axes height (`0.0` defaults to `0.11`).
 * @param label Optional borrowed NUL-terminated UTF-8 cardinal label (`NULL` defaults to `"N"`; `""` omits label).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target geographic subplot index.
 * @param x_frac Horizontal anchor in axes-fraction coordinates `[0.0, 1.0]`.
 * @param y_frac Vertical anchor in axes-fraction coordinates `[0.0, 1.0]`.
 * @param length_km Requested total bar distance in kilometers (`<= 0.0` or `NaN` auto-selects a clean step).
 * @param units Optional borrowed NUL-terminated UTF-8 distance units (`"km"` or `"mi"`; `NULL`/empty defaults to `"km"`).
 * @return `0` on success, or `-1` on error.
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
 * @param expr Borrowed non-NULL NUL-terminated UTF-8 chemical formula or reaction string.
 * @return Owned `PlotatoBuffer` containing the formatted UTF-8 string (release via
 *   `plotato_free_buffer()`), or `{ NULL, 0, 0 }` on error.
 */
PlotatoBuffer plotato_format_chem_formula(const char *expr);

/**
 * Return all 51 canonical built-in geographic projection names separated by `"\n"`.
 *
 * @return Owned `PlotatoBuffer` containing newline-separated UTF-8 projection names
 *   (release via `plotato_free_buffer()`), or `{ NULL, 0, 0 }` on error.
 */
PlotatoBuffer plotato_geo_projection_names(void);

/**
 * Switch subplot `ax_idx` to a built-in geographic projection by name (all 51 projections,
 * including `"spilhaus"`, `"healpix"`, `"natural_earth"`, `"wagner4"`, `"bonne"`, etc.).
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param projection Borrowed non-NULL NUL-terminated UTF-8 projection name.
 * @param center_lon Central meridian longitude in degrees (`NaN` uses projection default).
 * @param center_lat Central parallel latitude in degrees (`NaN` uses projection default).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target geographic subplot index.
 * @param values Borrowed row-major array of `nrows * ncols` scalar field values.
 * @param nrows Number of source latitude rows.
 * @param ncols Number of source longitude columns.
 * @param lon_min Western longitude edge of the source grid in degrees.
 * @param lon_max Eastern longitude edge of the source grid in degrees.
 * @param lat_min Southern latitude edge of the source grid in degrees.
 * @param lat_max Northern latitude edge of the source grid in degrees.
 * @param colormap Optional borrowed NUL-terminated UTF-8 colormap name (`NULL`/empty uses default).
 * @param vmin Lower color-scale bound (`NaN` auto-scales from finite data).
 * @param vmax Upper color-scale bound (`NaN` auto-scales from finite data).
 * @param interp Optional borrowed NUL-terminated UTF-8 resampling kernel (`"nearest"` or `"bilinear"`; `NULL`/empty uses bilinear).
 * @param nodata Sentinel value treated as transparent (`NaN` disables sentinel masking).
 * @param out_rows Target reprojected pixel height (`0` defaults to `256`).
 * @param out_cols Target reprojected pixel width (`0` defaults to `512`).
 * @param alpha Raster opacity in `(0.0, 1.0]` (`<= 0.0` or `NaN` defaults to `1.0`).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param kind Optional borrowed NUL-terminated UTF-8 projection kind (`"schmidt"` or `"wulff"`; `NULL`/empty defaults to `"schmidt"`).
 * @param grid_spacing_deg Angular gridline spacing in degrees (`<= 0.0` or `NaN` defaults to `10.0`).
 * @param show_cardinals Non-zero to draw N/E/S/W cardinal labels around the primitive circle.
 * @return `0` on success, or `-1` on error.
 */
int32_t plotato_add_stereonet_grid(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *kind,
    double grid_spacing_deg,
    int32_t show_cardinals
);

/**
 * Project geological planes `(strikes_deg, dips_deg)` onto a stereonet on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param strikes_deg Borrowed array of `n` plane strike azimuths in degrees (right-hand rule).
 * @param dips_deg Borrowed array of `n` plane dip angles in degrees `[0, 90]`.
 * @param n Number of planes.
 * @param kind Optional borrowed NUL-terminated UTF-8 projection kind (`"schmidt"` or `"wulff"`).
 * @param color Optional borrowed NUL-terminated UTF-8 great-circle stroke color (`NULL`/empty uses theme cycle).
 * @param linewidth Stroke width in points (`<= 0.0` uses default).
 * @return `0` on success, or `-1` on error.
 */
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

/**
 * Project linear poles `(trends_deg, plunges_deg)` onto a stereonet on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param trends_deg Borrowed array of `n` pole trend azimuths in degrees.
 * @param plunges_deg Borrowed array of `n` pole plunge angles in degrees `[0, 90]`.
 * @param n Number of linear poles.
 * @param kind Optional borrowed NUL-terminated UTF-8 projection kind (`"schmidt"` or `"wulff"`).
 * @param color Optional borrowed NUL-terminated UTF-8 marker color (`NULL`/empty uses theme cycle).
 * @param marker_size Marker area in square points (`<= 0.0` uses default).
 * @return `0` on success, or `-1` on error.
 */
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
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param trend_deg Cone axis trend azimuth in degrees.
 * @param plunge_deg Cone axis plunge angle in degrees.
 * @param half_angle_deg Small-circle cone half-angle in degrees.
 * @param kind Optional borrowed NUL-terminated UTF-8 projection kind (`"schmidt"` or `"wulff"`).
 * @param color Optional borrowed NUL-terminated UTF-8 stroke color (`NULL`/empty uses theme cycle).
 * @param linewidth Stroke width in points (`<= 0.0` uses default).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param dirs_xyz Borrowed flat array of `3 * n` crystal direction vectors `[x0, y0, z0, ...]`.
 * @param n Number of crystal orientations.
 * @param kind Optional borrowed NUL-terminated UTF-8 projection kind (`"schmidt"` or `"wulff"`).
 * @param show_grid Non-zero to draw angular interior gridlines in the IPF triangle.
 * @param color_by_ipf Non-zero to shade each orientation using standard IPF RGB symmetry coloring.
 * @param color Optional borrowed NUL-terminated UTF-8 uniform fallback color when `color_by_ipf == 0`.
 * @param marker_size Marker area in square points (`<= 0.0` uses default).
 * @param labels Optional borrowed array of `n` nullable UTF-8 point annotations (`NULL` omits labels).
 * @return `0` on success, or `-1` on error.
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

/**
 * Configure an RF/microwave Smith Chart grid on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param show_admittance Non-zero to overlay constant-conductance/susceptance admittance circles.
 * @param show_vswr_circles Non-zero to overlay concentric constant-VSWR circles.
 * @return `0` on success, or `-1` on error.
 */
int32_t plotato_add_smith_grid(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    int32_t show_admittance,
    int32_t show_vswr_circles
);

/**
 * Plot complex impedance `(z_real, z_imag)` normalized by `z0` onto a Smith Chart on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param z_real Borrowed array of `n` resistance components in Ohms.
 * @param z_imag Borrowed array of `n` reactance components in Ohms.
 * @param n Number of impedance samples.
 * @param z0 Characteristic reference impedance in Ohms (typically `50.0`).
 * @param color Optional borrowed NUL-terminated UTF-8 trace color (`NULL`/empty uses theme cycle).
 * @param linewidth Trace stroke width in points (`<= 0.0` uses theme default).
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL`/empty omits legend entry).
 * @return `0` on success, or `-1` on error.
 */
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param p_top Upper pressure bound in hPa (`<= 0.0` or `NaN` uses default `100.0`).
 * @param p_bottom Surface pressure bound in hPa (`<= 0.0` or `NaN` uses default `1050.0`).
 * @param tmin Minimum surface temperature in degrees Celsius (`NaN` uses default `-40.0`).
 * @param tmax Maximum surface temperature in degrees Celsius (`NaN` uses default `40.0`).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param pressure_hpa Borrowed array of `n` atmospheric pressure levels in hPa.
 * @param temp_c Borrowed array of `n` environmental air temperatures in degrees Celsius.
 * @param dewpoint_c Optional borrowed array of `n` dewpoint temperatures in degrees Celsius (`NULL` omits dewpoint).
 * @param n Number of sounding levels.
 * @param show_parcel Non-zero to trace the lifted surface parcel profile.
 * @param shade_cape_cin Non-zero to shade positive CAPE and negative CIN buoyancy regions.
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param show_rings Non-zero to draw concentric hyperbolic-distance rings.
 * @param tiling_p Schlafli polygon sides `p` for hyperbolic `{p, q}` tessellation (`0` disables tiling).
 * @param tiling_q Schlafli vertex degree `q` for hyperbolic `{p, q}` tessellation (`0` disables tiling).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param edges_xy Borrowed flat array of `4 * n_edges` endpoint coordinates `[x0, y0, x1, y1, ...]` inside the unit disk.
 * @param n_edges Number of geodesic edges.
 * @param color Optional borrowed NUL-terminated UTF-8 stroke color (`NULL`/empty uses theme cycle).
 * @param linewidth Stroke width in points (`<= 0.0` uses theme default).
 * @param alpha Edge opacity in `(0.0, 1.0]` (`<= 0.0` defaults to `1.0`).
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL`/empty omits legend entry).
 * @return `0` on success, or `-1` on error.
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

/**
 * Plot nodes `(x, y)` and optional labels in the Poincare unit disk on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param x Borrowed array of `n` x-coordinates inside the unit disk.
 * @param y Borrowed array of `n` y-coordinates inside the unit disk.
 * @param n Number of nodes.
 * @param labels Optional borrowed array of `n` nullable UTF-8 node labels (`NULL` omits labels).
 * @param color Optional borrowed NUL-terminated UTF-8 marker color (`NULL`/empty uses theme cycle).
 * @param marker_size Base marker area in square points (`<= 0.0` uses default).
 * @param scale_by_conformal Non-zero to scale node sizes by the hyperbolic conformal factor `(1 - r^2)`.
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL`/empty omits legend entry).
 * @return `0` on success, or `-1` on error.
 */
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

/**
 * Configure a 3D projected quaternary tetrahedron composition frame on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param azim_deg Viewing azimuth angle in degrees (`NaN` uses default).
 * @param elev_deg Viewing elevation angle in degrees (`NaN` uses default).
 * @param label_a Optional borrowed NUL-terminated UTF-8 label for vertex A (`NULL`/empty defaults to `"A"`).
 * @param label_b Optional borrowed NUL-terminated UTF-8 label for vertex B (`NULL`/empty defaults to `"B"`).
 * @param label_c Optional borrowed NUL-terminated UTF-8 label for vertex C (`NULL`/empty defaults to `"C"`).
 * @param label_d Optional borrowed NUL-terminated UTF-8 label for vertex D (`NULL`/empty defaults to `"D"`).
 * @return `0` on success, or `-1` on error.
 */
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

/**
 * Add depth-sorted 3D scatter points `(a, b, c, d)` inside a quaternary tetrahedron on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param a Borrowed array of `n` component-A fractions.
 * @param b Borrowed array of `n` component-B fractions.
 * @param c Borrowed array of `n` component-C fractions.
 * @param d Borrowed array of `n` component-D fractions.
 * @param n Number of quaternary points.
 * @param azim_deg Viewing azimuth angle in degrees (`NaN` uses default).
 * @param elev_deg Viewing elevation angle in degrees (`NaN` uses default).
 * @param color Optional borrowed NUL-terminated UTF-8 marker color (`NULL`/empty uses theme cycle).
 * @param marker_size Marker area in square points (`<= 0.0` uses theme default).
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL`/empty omits legend entry).
 * @return `0` on success, or `-1` on error.
 */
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

/**
 * Plot a projected 3D path `(a, b, c, d)` inside a quaternary tetrahedron on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param a Borrowed array of `n` component-A fractions.
 * @param b Borrowed array of `n` component-B fractions.
 * @param c Borrowed array of `n` component-C fractions.
 * @param d Borrowed array of `n` component-D fractions.
 * @param n Number of trajectory vertices.
 * @param azim_deg Viewing azimuth angle in degrees (`NaN` uses default).
 * @param elev_deg Viewing elevation angle in degrees (`NaN` uses default).
 * @param color Optional borrowed NUL-terminated UTF-8 line color (`NULL`/empty uses theme cycle).
 * @param linewidth Stroke width in points (`<= 0.0` uses theme default).
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL`/empty omits legend entry).
 * @return `0` on success, or `-1` on error.
 */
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
 *
 * @param fig Non-NULL mutable figure handle.
 * @param axes_ids Borrowed array of `n` (`>= 2`) zero-based subplot IDs forming the split axis.
 * @param seg_lo Borrowed array of `n` lower segment bounds.
 * @param seg_hi Borrowed array of `n` upper segment bounds.
 * @param n Number of axis segments (`>= 2`).
 * @param is_y Non-zero for a broken vertical (Y) axis; `0` for a broken horizontal (X) axis.
 * @param diagonal_slash_size Break-mark diagonal slash size in points (`<= 0.0` uses default).
 * @param apply_ratios Non-zero to proportionally scale subplot width/height ratios to segment spans.
 * @return `0` on success, or `-1` on error.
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

/**
 * Plot a reaction coordinate / Jablonski energy-level diagram from a JSON specification on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param spec_json Borrowed non-NULL NUL-terminated UTF-8 JSON object encoding pathways and config.
 * @return `0` on success, or `-1` on error.
 */
int32_t plotato_add_energy_diagram(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *spec_json
);

/**
 * Plot a 1D NMR spectrum `(ppm, intensity)` on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param ppm Borrowed array of `n` chemical shift values in ppm.
 * @param intensity Borrowed array of `n` spectral intensity values.
 * @param n Number of spectral points.
 * @param invert_x Non-zero to invert the chemical shift axis (IUPAC convention).
 * @param auto_pick_peaks Non-zero to detect and annotate major peaks automatically.
 * @param color Optional borrowed NUL-terminated UTF-8 trace color (`NULL`/empty uses theme cycle).
 * @param linewidth Stroke width in points (`<= 0.0` uses theme default).
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL`/empty omits legend entry).
 * @return `0` on success, or `-1` on error.
 */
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

/**
 * Plot an infrared spectrum `(wavenumber_cm1, response)` on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param wavenumber_cm1 Borrowed array of `n` wavenumber values in cm^-1.
 * @param response Borrowed array of `n` transmittance (%) or absorbance values.
 * @param n Number of spectral points.
 * @param transmittance Non-zero if `response` is percent transmittance; `0` for absorbance.
 * @param show_bands Non-zero to shade diagnostic functional-group wavenumber bands.
 * @param color Optional borrowed NUL-terminated UTF-8 trace color (`NULL`/empty uses theme cycle).
 * @param linewidth Stroke width in points (`<= 0.0` uses theme default).
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL`/empty omits legend entry).
 * @return `0` on success, or `-1` on error.
 */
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

/**
 * Plot a head-to-tail mass-spectrometry mirror plot on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param query_mz Borrowed array of `n_query` query m/z peak positions.
 * @param query_int Borrowed array of `n_query` query peak intensities.
 * @param n_query Number of query spectrum peaks.
 * @param ref_mz Borrowed array of `n_ref` reference library m/z peak positions.
 * @param ref_int Borrowed array of `n_ref` reference peak intensities.
 * @param n_ref Number of reference spectrum peaks.
 * @param mz_tolerance Mass matching tolerance in Da (`<= 0.0` uses default).
 * @param show_cosine_badge Non-zero to display the computed cosine similarity score badge.
 * @param show_peak_labels Non-zero to label prominent matched m/z peaks.
 * @param query_label Optional borrowed NUL-terminated UTF-8 legend label for the top query spectrum.
 * @param ref_label Optional borrowed NUL-terminated UTF-8 legend label for the inverted reference spectrum.
 * @return `0` on success, or `-1` on error.
 */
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

/**
 * Plot a cyclic voltammogram `(potential, current)` on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param potential Borrowed array of `n` electrode potential values in V.
 * @param current Borrowed array of `n` measured current values.
 * @param n Number of samples.
 * @param iupac Non-zero for IUPAC sign/axis convention; `0` for US polarographic convention.
 * @param detect_peaks Non-zero to automatically detect and annotate anodic/cathodic peaks.
 * @param color Optional borrowed NUL-terminated UTF-8 trace color (`NULL`/empty uses theme cycle).
 * @param linewidth Stroke width in points (`<= 0.0` uses theme default).
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL`/empty omits legend entry).
 * @return `0` on success, or `-1` on error.
 */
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

/**
 * Plot an EIS Nyquist impedance curve `(z_real, z_imag)` on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param z_real Borrowed array of `n` real impedance values `Z'` in Ohms.
 * @param z_imag Borrowed array of `n` imaginary impedance values `Z''` in Ohms.
 * @param n Number of frequency points.
 * @param fit_randles Non-zero to overlay a fitted Randles equivalent-circuit semicircle.
 * @param color Optional borrowed NUL-terminated UTF-8 marker/line color (`NULL`/empty uses theme cycle).
 * @param marker_size Marker area in square points (`<= 0.0` uses theme default).
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL`/empty omits legend entry).
 * @return `0` on success, or `-1` on error.
 */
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

/**
 * Plot EIS Bode magnitude (`|Z|` vs frequency) on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param frequencies Borrowed array of `n` strictly positive excitation frequencies in Hz.
 * @param z_real Borrowed array of `n` real impedance values `Z'` in Ohms.
 * @param z_imag Borrowed array of `n` imaginary impedance values `Z''` in Ohms.
 * @param n Number of frequency points.
 * @param color Optional borrowed NUL-terminated UTF-8 trace color (`NULL`/empty uses theme cycle).
 * @param linewidth Stroke width in points (`<= 0.0` uses theme default).
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL`/empty omits legend entry).
 * @return `0` on success, or `-1` on error.
 */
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

/**
 * Plot EIS Bode phase angle (`phase` vs frequency) on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param frequencies Borrowed array of `n` strictly positive excitation frequencies in Hz.
 * @param z_real Borrowed array of `n` real impedance values `Z'` in Ohms.
 * @param z_imag Borrowed array of `n` imaginary impedance values `Z''` in Ohms.
 * @param n Number of frequency points.
 * @param negate_phase Non-zero to plot `-phase` (positive capacitive phase convention).
 * @param show_45deg_line Non-zero to draw a 45-degree reference horizontal guide line.
 * @param color Optional borrowed NUL-terminated UTF-8 trace color (`NULL`/empty uses theme cycle).
 * @param linewidth Stroke width in points (`<= 0.0` uses theme default).
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL`/empty omits legend entry).
 * @return `0` on success, or `-1` on error.
 */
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

/**
 * Plot an Arrhenius kinetics regression `(temperatures_k, rate_constants)` on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param temperatures_k Borrowed array of `n` strictly positive temperatures in Kelvin.
 * @param rate_constants Borrowed array of `n` strictly positive reaction rate constants `k`.
 * @param n Number of kinetics observations.
 * @param log10_mode Non-zero to plot `log10(k)` instead of `ln(k)`.
 * @param show_confidence_band Non-zero to draw the 95% OLS regression confidence band.
 * @param show_celsius_top Non-zero to add a secondary top Celsius temperature axis.
 * @param color Optional borrowed NUL-terminated UTF-8 trace color (`NULL`/empty uses theme cycle).
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL`/empty omits legend entry).
 * @return `0` on success, or `-1` on error.
 */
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

/**
 * Plot a binary isothermal tie-line with lever-rule phase brackets on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param x_alpha Composition of the alpha phase boundary.
 * @param x_beta Composition of the beta phase boundary.
 * @param temperature Isothermal temperature coordinate of the tie-line.
 * @param x0 Overall alloy composition between `x_alpha` and `x_beta`.
 * @param alpha_name Optional borrowed NUL-terminated UTF-8 label for the alpha phase (`NULL`/empty uses default).
 * @param beta_name Optional borrowed NUL-terminated UTF-8 label for the beta phase (`NULL`/empty uses default).
 * @param show_brackets Non-zero to draw annotated lever-rule fraction brackets.
 * @return `0` on success, or `-1` on error.
 */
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param name Borrowed non-NULL NUL-terminated UTF-8 preset molecule name.
 * @param x Inset anchor x-coordinate (ignored when `width <= 0.0` or `NaN`).
 * @param y Inset anchor y-coordinate (ignored when `width <= 0.0` or `NaN`).
 * @param width Inset box width (`<= 0.0` or `NaN` lays out across the full axes).
 * @param height Inset box height (`<= 0.0` or `NaN` matches `width` or full axes).
 * @return `0` on success, or `-1` on error.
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

/**
 * Compute two-sample Welch's t-test two-sided p-value.
 *
 * @param a Borrowed array of `na` finite sample values for group A.
 * @param na Number of observations in group A (`>= 2`).
 * @param b Borrowed array of `nb` finite sample values for group B.
 * @param nb Number of observations in group B (`>= 2`).
 * @return Two-sided Welch's t-test p-value in `[0.0, 1.0]`, or `NaN` on invalid/insufficient input.
 */
double plotato_welch_ttest_pvalue(
    const double *a,
    size_t na,
    const double *b,
    size_t nb
);

/**
 * Compute two-sided Mann-Whitney U (Wilcoxon rank-sum) p-value.
 *
 * @param a Borrowed array of `na` finite sample values for group A.
 * @param na Number of observations in group A (`>= 1`).
 * @param b Borrowed array of `nb` finite sample values for group B.
 * @param nb Number of observations in group B (`>= 1`).
 * @return Two-sided Mann-Whitney U p-value in `[0.0, 1.0]`, or `NaN` on invalid/insufficient input.
 */
double plotato_mann_whitney_u_pvalue(
    const double *a,
    size_t na,
    const double *b,
    size_t nb
);

/**
 * Add a statistical significance bracket spanning `[x1, x2]` on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param x1 Left x-coordinate of the significance bracket.
 * @param x2 Right x-coordinate of the significance bracket.
 * @param y Vertical placement in data coordinates (`NaN` auto-stacks above plotted data).
 * @param label Optional borrowed NUL-terminated UTF-8 annotation string used when `pvalue` is `NaN`.
 * @param pvalue Optional p-value formatted as significance stars/text (`NaN` falls back to `label`).
 * @return `0` on success, or `-1` on error.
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
 *
 * @param data Borrowed row-major array of `n_rows * n_cols` feature values.
 * @param n_rows Number of observations (rows) to cluster.
 * @param n_cols Number of features (columns) per observation.
 * @param metric Optional borrowed NUL-terminated UTF-8 distance metric (`"euclidean"`, `"manhattan"`, `"cosine"`, `"correlation"`; `NULL`/empty defaults to `"euclidean"`).
 * @param method Optional borrowed NUL-terminated UTF-8 linkage method (`"average"`, `"single"`, `"complete"`, `"ward"`; `NULL`/empty defaults to `"average"`).
 * @param leaf_order_out Non-NULL caller-allocated output buffer of length `n_rows` receiving 0-based leaf indices.
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param data Borrowed row-major array of `n_rows * n_cols` feature values.
 * @param n_rows Number of observations (rows).
 * @param n_cols Number of features (columns).
 * @param metric Optional borrowed NUL-terminated UTF-8 distance metric (`NULL`/empty defaults to `"euclidean"`).
 * @param method Optional borrowed NUL-terminated UTF-8 linkage method (`NULL`/empty defaults to `"average"`).
 * @param orientation Optional borrowed NUL-terminated UTF-8 tree direction (`"top"`, `"bottom"`, `"left"`, `"right"`; `NULL`/empty defaults to `"top"`).
 * @param color Optional borrowed NUL-terminated UTF-8 branch stroke color (`NULL`/empty uses theme foreground).
 * @param linewidth Branch stroke width in points (`<= 0.0` uses theme default).
 * @param leaf_order_out Optional caller-allocated output buffer of length `n_rows` receiving 0-based leaf order (`NULL` to omit).
 * @return `0` on success, or `-1` on error.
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

/**
 * Plot Kaplan-Meier survival curves for `n_groups` concatenated in `(times, events)` on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param times Borrowed flat array of `sum(group_lens)` event/censoring times.
 * @param events Borrowed flat array of `sum(group_lens)` event indicators (`!= 0` observed event, `0` right-censored).
 * @param group_lens Borrowed array of `n_groups` cohort sizes.
 * @param group_labels Optional borrowed array of `n_groups` nullable UTF-8 cohort names (`NULL` uses defaults).
 * @param n_groups Number of survival cohorts.
 * @param show_ci Non-zero to shade Greenwood confidence intervals around each survival curve.
 * @param show_censors Non-zero to draw tick marks at right-censored times.
 * @param show_median Non-zero to mark median survival time (`S(t) = 0.5`).
 * @param show_pvalue Non-zero to annotate the log-rank test p-value when `n_groups >= 2`.
 * @return `0` on success, or `-1` on error.
 */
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param group_names Borrowed array of `n_groups` non-NULL UTF-8 cohort names.
 * @param n_groups Number of rows (cohorts) in the risk table.
 * @param eval_times Borrowed array of `n_times` time ticks matching the survival axis.
 * @param n_times Number of evaluation time columns.
 * @param counts Borrowed row-major `n_groups * n_times` array of subjects at risk.
 * @param colors Optional borrowed array of `n_groups` nullable UTF-8 row label colors (`NULL` uses theme cycle).
 * @return `0` on success, or `-1` on error.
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

/**
 * Fit and plot 4-parameter logistic (4PL) Hill dose-response curves for `n_groups` on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param doses Borrowed flat array of `sum(group_lens)` strictly positive concentrations/doses.
 * @param responses Borrowed flat array of `sum(group_lens)` measured assay responses.
 * @param group_lens Borrowed array of `n_groups` sample counts per compound/cohort.
 * @param group_labels Optional borrowed array of `n_groups` nullable UTF-8 legend labels (`NULL` uses defaults).
 * @param n_groups Number of dose-response groups.
 * @param show_ic50 Non-zero to draw vertical IC50/EC50 drop lines and annotations.
 * @param show_replicates Non-zero to plot individual replicate data points alongside fitted curves.
 * @return `0` on success, or `-1` on error.
 */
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param chroms Borrowed array of `n` non-NULL UTF-8 chromosome names (e.g. `"1"`, `"X"`).
 * @param positions Borrowed array of `n` base-pair genomic positions.
 * @param pvalues Borrowed array of `n` variant association p-values in `(0, 1]`.
 * @param n Number of genetic variants.
 * @param genome_wide_p Genome-wide significance p-value threshold (`<= 0.0` or `NaN` defaults to `5e-8`).
 * @param suggestive_p Suggestive significance p-value threshold (`<= 0.0` or `NaN` defaults to `1e-5`).
 * @return `0` on success, or `-1` on error.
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

/**
 * Plot a mirrored two-trait GWAS Miami plot on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param chroms_top Borrowed array of `n_top` non-NULL UTF-8 chromosome names for the upper trait.
 * @param pos_top Borrowed array of `n_top` base-pair positions for the upper trait.
 * @param p_top Borrowed array of `n_top` p-values for the upper trait.
 * @param labels_top Optional borrowed array of `n_top` nullable UTF-8 variant callouts (`NULL` omits labels).
 * @param n_top Number of variants in the upper trait.
 * @param chroms_bottom Borrowed array of `n_bottom` non-NULL UTF-8 chromosome names for the lower trait.
 * @param pos_bottom Borrowed array of `n_bottom` base-pair positions for the lower trait.
 * @param p_bottom Borrowed array of `n_bottom` p-values for the lower trait.
 * @param labels_bottom Optional borrowed array of `n_bottom` nullable UTF-8 variant callouts (`NULL` omits labels).
 * @param n_bottom Number of variants in the lower trait.
 * @param genome_wide_p Genome-wide significance threshold (`<= 0.0` or `NaN` defaults to `5e-8`).
 * @param suggestive_p Suggestive significance threshold (`<= 0.0` or `NaN` defaults to `1e-5`).
 * @param top_label Optional borrowed NUL-terminated UTF-8 label for the upper trait panel.
 * @param bottom_label Optional borrowed NUL-terminated UTF-8 label for the lower trait panel.
 * @return `0` on success, or `-1` on error.
 */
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param groups Borrowed array of `n_groups` non-NULL UTF-8 cell-type/cluster names.
 * @param n_groups Number of cell groups (rows).
 * @param genes Borrowed array of `n_genes` non-NULL UTF-8 marker gene symbols.
 * @param n_genes Number of marker genes (columns).
 * @param pct_expressed Borrowed row-major `n_groups * n_genes` array of expressing cell percentages (`0..100` or `0..1`).
 * @param mean_expr Borrowed row-major `n_groups * n_genes` array of mean expression values mapped to dot color.
 * @param cmap Optional borrowed NUL-terminated UTF-8 colormap name (`NULL`/empty uses default).
 * @param vmin Lower color-scale bound (`NaN` auto-scales from finite expression values).
 * @param vmax Upper color-scale bound (`NaN` auto-scales from finite expression values).
 * @param min_dot_size Minimum marker area in square points (`<= 0.0` or `NaN` uses default).
 * @param max_dot_size Maximum marker area in square points (`<= 0.0` or `NaN` uses default).
 * @param show_grid Non-zero to draw subtle cell-by-gene guide gridlines.
 * @param gene_label_rotation Rotation angle in degrees for x-axis gene labels (`NaN` uses default).
 * @return `0` on success, or `-1` on error.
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

/**
 * Plot the intersection-size bar panel of an UpSet diagram on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index for the vertical intersection bar chart.
 * @param set_names Borrowed array of `n_sets` non-NULL UTF-8 set names (`1..=64`).
 * @param n_sets Number of sets.
 * @param masks Borrowed array of `n_items` bitmasks encoding each item's set memberships.
 * @param n_items Number of items.
 * @param sort_by Optional borrowed NUL-terminated UTF-8 sort order (`"freq"` or `"degree"`; `NULL`/empty defaults to `"freq"`).
 * @param min_count Minimum intersection cardinality required for display (`0` includes all non-empty intersections).
 * @param max_intersections Maximum number of intersection columns to display (`0` shows all).
 * @param show_counts Non-zero to print numeric intersection counts above bars.
 * @return `0` on success, or `-1` on error.
 */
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

/**
 * Plot the membership dot-matrix panel of an UpSet diagram on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index for the set-membership dot matrix.
 * @param set_names Borrowed array of `n_sets` non-NULL UTF-8 set names (`1..=64`).
 * @param n_sets Number of sets.
 * @param masks Borrowed array of `n_items` bitmasks encoding each item's set memberships.
 * @param n_items Number of items.
 * @param sort_by Optional borrowed NUL-terminated UTF-8 sort order (`"freq"` or `"degree"`; `NULL`/empty defaults to `"freq"`).
 * @param min_count Minimum intersection cardinality required for display.
 * @param max_intersections Maximum number of intersection columns to display (`0` shows all).
 * @param show_counts Non-zero to match the count-annotation option of the companion bar panel.
 * @return `0` on success, or `-1` on error.
 */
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

/**
 * Plot the horizontal per-set totals panel of an UpSet diagram on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index for the horizontal set-size bar panel.
 * @param set_names Borrowed array of `n_sets` non-NULL UTF-8 set names (`1..=64`).
 * @param n_sets Number of sets.
 * @param masks Borrowed array of `n_items` bitmasks encoding each item's set memberships.
 * @param n_items Number of items.
 * @param sort_by Optional borrowed NUL-terminated UTF-8 sort order (`"freq"` or `"degree"`; `NULL`/empty defaults to `"freq"`).
 * @param min_count Minimum intersection cardinality filter.
 * @param max_intersections Maximum number of intersection columns (`0` shows all).
 * @param show_counts Non-zero to print per-set totals beside each horizontal bar.
 * @return `0` on success, or `-1` on error.
 */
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

/**
 * Populate all three UpSet panels across `(ax_bars, ax_matrix, ax_set_sizes)` in one call.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_bars Zero-based subplot index for the vertical intersection-size bars.
 * @param ax_matrix Zero-based subplot index for the membership dot matrix.
 * @param ax_set_sizes Zero-based subplot index for the horizontal per-set totals.
 * @param set_names Borrowed array of `n_sets` non-NULL UTF-8 set names (`1..=64`).
 * @param n_sets Number of sets.
 * @param masks Borrowed array of `n_items` bitmasks encoding each item's set memberships.
 * @param n_items Number of items.
 * @param sort_by Optional borrowed NUL-terminated UTF-8 sort order (`"freq"` or `"degree"`; `NULL`/empty defaults to `"freq"`).
 * @param min_count Minimum intersection cardinality filter.
 * @param max_intersections Maximum number of intersection columns (`0` shows all).
 * @param show_counts Non-zero to annotate numeric counts on bars.
 * @return `0` on success, or `-1` on error.
 */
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

/**
 * Plot a gene structure / Sashimi exon-intron track from a JSON specification on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param spec_json Borrowed non-NULL NUL-terminated UTF-8 JSON object encoding transcripts, exons, and splice junctions.
 * @return `0` on success, or `-1` on error.
 */
int32_t plotato_add_gene_track(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *spec_json
);

/**
 * Parse a Newick string and render a phylogenetic tree (`"rectangular"`, `"slanted"`,
 * or `"circular"`) onto `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param newick Borrowed non-NULL NUL-terminated UTF-8 Newick phylogeny string.
 * @param layout Optional borrowed NUL-terminated UTF-8 layout (`"rectangular"`, `"slanted"`, or `"circular"`; `NULL`/empty defaults to `"rectangular"`).
 * @param use_branch_lengths Non-zero to scale branch lengths from Newick weights; `0` for cladogram mode.
 * @param show_support Non-zero to annotate internal node bootstrap/support values.
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param pwm Borrowed row-major array of `n_positions * K` symbol probabilities (`K = 4` for DNA/RNA, `K = 20` for protein).
 * @param n_positions Number of motif columns.
 * @param alphabet Optional borrowed NUL-terminated UTF-8 alphabet (`"dna"`, `"rna"`, or `"protein"`; `NULL`/empty defaults to `"dna"`).
 * @param sample_size Optional sequence count for small-sample entropy correction (`0` disables correction).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param patient_ids Optional borrowed array of `n` nullable UTF-8 patient identifiers (`NULL` omits bar labels).
 * @param change_pct Borrowed array of `n` best percent changes in target lesion sum.
 * @param responses Optional borrowed array of `n` nullable UTF-8 RECIST categories (`"CR"`, `"PR"`, `"SD"`, `"PD"`; `NULL` auto-infers from `change_pct`).
 * @param n Number of patients.
 * @param sort_descending Non-zero to sort bars from highest growth to deepest shrinkage.
 * @param pd_threshold Progressive disease percent threshold (`NaN` defaults to `+20.0`).
 * @param pr_threshold Partial response percent threshold (`NaN` defaults to `-30.0`).
 * @param show_thresholds Non-zero to draw horizontal dashed RECIST threshold guides.
 * @param show_legend Non-zero to display the RECIST response category legend.
 * @return `0` on success, or `-1` on error.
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

/**
 * Plot a clinical swimmer lane timeline from a JSON specification on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param spec_json Borrowed non-NULL NUL-terminated UTF-8 JSON object encoding patient lanes, events, and styling.
 * @return `0` on success, or `-1` on error.
 */
int32_t plotato_add_swimmer(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *spec_json
);

/**
 * Plot a genomic OncoPrint alteration matrix from a JSON specification on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param spec_json Borrowed non-NULL NUL-terminated UTF-8 JSON object encoding genes, samples, and alteration glyphs.
 * @return `0` on success, or `-1` on error.
 */
int32_t plotato_add_oncoprint(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *spec_json
);

/**
 * Plot a protein backbone Ramachandran `(phi, psi)` torsion-angle diagram on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param phi Borrowed array of `n` backbone phi dihedral angles in degrees `[-180, 180]`.
 * @param psi Borrowed array of `n` backbone psi dihedral angles in degrees `[-180, 180]`.
 * @param labels Optional borrowed array of `n` nullable UTF-8 residue labels (`NULL` omits labels).
 * @param n Number of residues.
 * @param show_crosshairs Non-zero to draw `phi = 0` and `psi = 0` origin crosshairs.
 * @param show_region_labels Non-zero to label favored secondary-structure regions (`alpha`, `beta`, `L-alpha`).
 * @param label_outliers Non-zero to annotate residues falling outside favored/allowed contours.
 * @param show_legend Non-zero to display the contour/outlier classification legend.
 * @return `0` on success, or `-1` on error.
 */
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
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param spec_json Borrowed non-NULL NUL-terminated UTF-8 JSON object encoding chromosomes, tracks, and ribbons.
 * @return `0` on success, or `-1` on error.
 */
int32_t plotato_add_circos_ideogram(
    PlotatoFigure *fig,
    uint32_t ax_idx,
    const char *spec_json
);

/**
 * Plot flow cytometry events `(x, y)` with a polygon gate `(gate_x, gate_y)` on `ax_idx`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param x Borrowed array of `n` horizontal channel intensities.
 * @param y Borrowed array of `n` vertical channel intensities.
 * @param n Number of cytometry events.
 * @param gate_x Borrowed array of `n_gate` polygon gate vertex x-coordinates.
 * @param gate_y Borrowed array of `n_gate` polygon gate vertex y-coordinates.
 * @param n_gate Number of gate polygon vertices (`>= 3`).
 * @param gate_name Optional borrowed NUL-terminated UTF-8 population gate label (`NULL`/empty uses default).
 * @param plot_mode Optional borrowed NUL-terminated UTF-8 rendering mode (`"scatter"`, `"density"`, or `"contour"`; `NULL`/empty uses default).
 * @param x_logicle Non-zero to apply a Logicle biexponential transform to the x-axis.
 * @param y_logicle Non-zero to apply a Logicle biexponential transform to the y-axis.
 * @param transform_gate_vertices Non-zero to apply active Logicle transforms to `(gate_x, gate_y)` before testing containment.
 * @param show_counts Non-zero to annotate gated event count and percentage inside the gate.
 * @param show_legend Non-zero to display the gate legend.
 * @param gate_color Optional borrowed NUL-terminated UTF-8 gate outline color (`NULL`/empty uses theme accent).
 * @return `0` on success, or `-1` on error.
 */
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
 *
 * @param fig Non-NULL mutable figure handle.
 * @param name Borrowed non-NULL NUL-terminated UTF-8 journal preset name.
 * @param columns Column width multiplier (e.g. `1.0` single-column, `1.5` intermediate, `2.0` full-width).
 * @param aspect Height-to-width aspect ratio (`0.0` or `NaN` uses the preset's grid-scaled default).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param x Borrowed array of `n` anchor x-coordinates in data space.
 * @param y Borrowed array of `n` anchor y-coordinates in data space.
 * @param labels Borrowed array of `n` non-NULL NUL-terminated UTF-8 label strings.
 * @param n Number of labels to place.
 * @param obstacle_x Optional borrowed array of `n_obstacles` additional obstacle x-coordinates (`NULL` collects obstacles from existing series).
 * @param obstacle_y Optional borrowed array of `n_obstacles` additional obstacle y-coordinates (`NULL` with `n_obstacles == 0`).
 * @param n_obstacles Number of custom obstacle points (`0` uses existing plotted series).
 * @param pad_pt Minimum padding between label bounding boxes in points (`< 0.0` or `NaN` uses default).
 * @param point_pad_pt Minimum clearance from anchor/obstacle points in points (`< 0.0` or `NaN` uses default).
 * @param max_iter Maximum force-relaxation iterations (`0` uses default).
 * @param draw_arrows Non-zero to draw leader lines from displaced labels to their anchor points.
 * @param arrow_color Optional borrowed NUL-terminated UTF-8 leader line color (`NULL`/empty uses theme default).
 * @param arrow_width Leader line stroke width in points (`<= 0.0` or `NaN` uses default).
 * @param min_arrow_len_pt Minimum displacement in points before a leader line is drawn (`< 0.0` or `NaN` uses default).
 * @param font_size Label font size in points (`<= 0.0` or `NaN` uses theme default).
 * @param text_color Optional borrowed NUL-terminated UTF-8 label text color (`NULL`/empty uses theme ink).
 * @param bold Non-zero to render labels in bold weight.
 * @param clamp_to_box Non-zero to clamp displaced labels inside the axes frame.
 * @return `0` on success, or `-1` on error.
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
 *
 * @param figs Borrowed array of `n` nullable pointers to input `PlotatoFigure` handles (not consumed).
 * @param n Number of horizontal slots (`>= 1`).
 * @param width_ratios Optional borrowed array of `n` finite positive width ratios (`NULL` uses proportional widths).
 * @return Newly allocated composed `PlotatoFigure *` owned by the caller (release via
 *   `plotato_figure_free()`), or `NULL` on error.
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
 *
 * @param figs Borrowed array of `n` nullable pointers to input `PlotatoFigure` handles (not consumed).
 * @param n Number of vertical slots (`>= 1`).
 * @param height_ratios Optional borrowed array of `n` finite positive height ratios (`NULL` uses proportional heights).
 * @return Newly allocated composed `PlotatoFigure *` owned by the caller (release via
 *   `plotato_figure_free()`), or `NULL` on error.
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
 *
 * @param figs Borrowed row-major array of `nrows * ncols` nullable pointers to input `PlotatoFigure` handles (not consumed).
 * @param nrows Number of composition rows (`>= 1`).
 * @param ncols Number of composition columns (`>= 1`).
 * @param width_ratios Optional borrowed array of `ncols` finite positive column width ratios (`NULL` for defaults).
 * @param height_ratios Optional borrowed array of `nrows` finite positive row height ratios (`NULL` for defaults).
 * @param abc_style Optional borrowed NUL-terminated UTF-8 automatic panel label template (e.g. `"(a)"`; `NULL` disables labels).
 * @param suptitle Optional borrowed NUL-terminated UTF-8 super-title (`NULL` omits suptitle).
 * @param collect_legends_side Optional borrowed NUL-terminated UTF-8 edge (`"top"`, `"bottom"`, `"left"`, `"right"`) collecting child legends (`NULL` leaves legends in place).
 * @return Newly allocated composed `PlotatoFigure *` owned by the caller (release via
 *   `plotato_figure_free()`), or `NULL` on error.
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
 * spanning cells).
 *
 * @param fig Borrowed figure handle (may be `NULL`).
 * @param row Zero-based grid row index.
 * @param col Zero-based grid column index.
 * @return Zero-based axes ID covering `(row, col)`, or `-1` if `fig` is `NULL`, out of bounds, or an empty spacer cell.
 */
int32_t plotato_figure_axes_at_cell(
    const PlotatoFigure *fig,
    uint32_t row,
    uint32_t col
);

/**
 * Aggregate and shade a 2D point cloud `(x, y)` (with optional `values`) onto subplot `axes_id`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param axes_id Zero-based target subplot index.
 * @param x Borrowed array of `n` point x-coordinates.
 * @param y Borrowed array of `n` point y-coordinates.
 * @param values Optional borrowed array of `n` scalar weights aggregated per pixel (`NULL` counts points).
 * @param n Number of points.
 * @param nx Horizontal aggregation raster width in pixels (`0` defaults to `600`).
 * @param ny Vertical aggregation raster height in pixels (`0` defaults to `400`).
 * @param agg Optional borrowed NUL-terminated UTF-8 reduction (`"count"`, `"sum"`, `"mean"`, `"min"`, `"max"`, `"any"`; `NULL` defaults to `"count"`).
 * @param how Optional borrowed NUL-terminated UTF-8 transfer function (`"eq_hist"`, `"log"`, `"cbrt"`, `"linear"`; `NULL` defaults to `"eq_hist"`).
 * @param cmap Optional borrowed NUL-terminated UTF-8 colormap name (`NULL` defaults to `"viridis"`).
 * @param spread_px Fixed pixel dilation radius applied to sparse pixels (`0` disables fixed spreading).
 * @param dynspread If `true`, adaptively dilates isolated pixels based on neighborhood density.
 * @param alpha Shaded raster opacity in `(0.0, 1.0]` (`<= 0.0` or `NaN` defaults to `1.0`).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param axes_id Zero-based target subplot index.
 * @param x Borrowed array of `n` polyline vertex x-coordinates (`NaN`/`Inf` breaks line segments).
 * @param y Borrowed array of `n` polyline vertex y-coordinates.
 * @param values Optional borrowed array of `n` per-vertex scalar values (`NULL` counts rasterized hits).
 * @param n Number of vertices.
 * @param nx Horizontal aggregation raster width in pixels (`0` defaults to `600`).
 * @param ny Vertical aggregation raster height in pixels (`0` defaults to `400`).
 * @param agg Optional borrowed NUL-terminated UTF-8 reduction (`NULL` defaults to `"count"`).
 * @param how Optional borrowed NUL-terminated UTF-8 transfer function (`NULL` defaults to `"eq_hist"`).
 * @param cmap Optional borrowed NUL-terminated UTF-8 colormap name (`NULL` defaults to `"viridis"`).
 * @param spread_px Fixed pixel dilation radius (`0` disables fixed spreading).
 * @param dynspread If `true`, adaptively dilates sparse rasterized pixels.
 * @param alpha Shaded raster opacity in `(0.0, 1.0]` (`<= 0.0` or `NaN` defaults to `1.0`).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param axes_id Zero-based target subplot index.
 * @param x Borrowed array of `n` point x-coordinates.
 * @param y Borrowed array of `n` point y-coordinates.
 * @param categories Borrowed array of `n` zero-based category indices in `[0, n_colors)`.
 * @param n Number of points.
 * @param colors Borrowed array of `n_colors` non-NULL NUL-terminated UTF-8 color strings.
 * @param n_colors Number of distinct category colors.
 * @param nx Horizontal aggregation raster width in pixels (`0` defaults to `600`).
 * @param ny Vertical aggregation raster height in pixels (`0` defaults to `400`).
 * @param how Optional borrowed NUL-terminated UTF-8 transfer function (`NULL` defaults to `"eq_hist"`).
 * @param spread_px Fixed pixel dilation radius (`0` disables fixed spreading).
 * @param dynspread If `true`, adaptively dilates isolated pixels.
 * @param alpha Shaded raster opacity in `(0.0, 1.0]` (`<= 0.0` or `NaN` defaults to `1.0`).
 * @return `0` on success, or `-1` on error.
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

/**
 * Render `fig` to publication vector SVG (UTF-8).
 *
 * @param fig Borrowed non-NULL figure handle.
 * @return Owned `PlotatoBuffer` containing UTF-8 SVG text (NUL-terminated at `ptr[len]`,
 *   release via `plotato_free_buffer()`), or `{ NULL, 0, 0 }` on error.
 */
PlotatoBuffer plotato_render_svg(const PlotatoFigure *fig);

/**
 * Render `fig` to RGBA8 PNG bytes at `dpi` via the hardware GPU rasterizer
 * (with automatic CPU fallback).
 *
 * @param fig Borrowed non-NULL figure handle.
 * @param dpi Output resolution in dots per inch (`0.0` uses the figure's configured DPI).
 * @return Owned `PlotatoBuffer` containing PNG bytes (release via `plotato_free_buffer()`),
 *   or `{ NULL, 0, 0 }` on error.
 */
PlotatoBuffer plotato_render_png(const PlotatoFigure *fig, double dpi);

/**
 * Render `fig` to RGBA8 PNG bytes at `dpi` via the pure-Rust CPU rasterizer,
 * without initializing a GPU context.
 *
 * @param fig Borrowed non-NULL figure handle.
 * @param dpi Output resolution in dots per inch (`0.0` uses the figure's configured DPI).
 * @return Owned `PlotatoBuffer` containing PNG bytes (release via `plotato_free_buffer()`),
 *   or `{ NULL, 0, 0 }` on error.
 */
PlotatoBuffer plotato_render_png_cpu(const PlotatoFigure *fig, double dpi);

/**
 * Render `fig` to publication lossless TIFF bytes at `dpi` via the GPU rasterizer
 * with automatic fallback to the pure-Rust CPU rasterizer.
 *
 * @param fig Borrowed non-NULL figure handle.
 * @param dpi Output resolution in dots per inch (`0.0` uses the figure's configured DPI).
 * @param compression Optional borrowed NUL-terminated UTF-8 compression codec (`"lzw"`, `"deflate"`, or `"none"`; `NULL` defaults to `"lzw"`).
 * @param include_alpha `false` for 3-channel RGB8 journal submission TIFFs; `true` for 4-channel RGBA8.
 * @return Owned `PlotatoBuffer` containing TIFF bytes (release via `plotato_free_buffer()`),
 *   or `{ NULL, 0, 0 }` on error.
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
 * @param fig Borrowed non-NULL figure handle.
 * @param dpi Output resolution in dots per inch (`0.0` uses the figure's configured DPI).
 * @param compression Optional borrowed NUL-terminated UTF-8 compression codec (`"lzw"`, `"deflate"`, or `"none"`; `NULL` defaults to `"lzw"`).
 * @param include_alpha `false` for 3-channel RGB8 journal submission TIFFs; `true` for 4-channel RGBA8.
 * @return Owned `PlotatoBuffer` containing TIFF bytes (release via `plotato_free_buffer()`),
 *   or `{ NULL, 0, 0 }` on error.
 */
PlotatoBuffer plotato_render_tiff_cpu(
    const PlotatoFigure *fig,
    double dpi,
    const char *compression,
    bool include_alpha
);

/**
 * Render `fig` to publication vector PDF bytes.
 *
 * @param fig Borrowed non-NULL figure handle.
 * @return Owned `PlotatoBuffer` containing PDF bytes (release via `plotato_free_buffer()`),
 *   or `{ NULL, 0, 0 }` on error.
 */
PlotatoBuffer plotato_render_pdf(const PlotatoFigure *fig);

/**
 * Render `fig` to a standalone interactive HTML5 document (UTF-8).
 *
 * @param fig Borrowed non-NULL figure handle.
 * @return Owned `PlotatoBuffer` containing UTF-8 HTML5 text (NUL-terminated at `ptr[len]`,
 *   release via `plotato_free_buffer()`), or `{ NULL, 0, 0 }` on error.
 */
PlotatoBuffer plotato_render_html(const PlotatoFigure *fig);

/**
 * Render `fig` to a self-contained, collision-free embeddable HTML fragment
 * (UTF-8, without `<!doctype html>`/`<html>`/`<body>`).
 *
 * @param fig Borrowed non-NULL figure handle.
 * @return Owned `PlotatoBuffer` containing a UTF-8 HTML fragment (NUL-terminated at `ptr[len]`,
 *   release via `plotato_free_buffer()`), or `{ NULL, 0, 0 }` on error.
 */
PlotatoBuffer plotato_render_embed_html(const PlotatoFigure *fig);

/**
 * Release a `PlotatoBuffer` returned by Plotato. Safe no-op on empty/null buffers.
 *
 * @param buf Owned `PlotatoBuffer` previously returned by a Plotato function; invalid after return.
 */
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
 * @param fig Borrowed non-NULL figure handle to lint.
 * @param journal Optional borrowed NUL-terminated UTF-8 journal preset name (`NULL` for general checks).
 * @param check_cvd If `true`, evaluate color-vision-deficiency distinguishability across series.
 * @param min_font_pt Minimum acceptable font size in points (`0.0` or `NaN` uses journal/default minimum).
 * @return Newly allocated NUL-terminated UTF-8 JSON string owned by the caller (release via
 *   `plotato_string_free()`), or `NULL` on error.
 */
char *plotato_figure_check_json(
    const PlotatoFigure *fig,
    const char *journal,
    bool check_cvd,
    double min_font_pt
);

/**
 * Release a NUL-terminated string returned by `plotato_figure_check_json()`. Safe no-op on `NULL`.
 *
 * @param s Nullable heap-allocated string previously returned by Plotato; invalid after return.
 */
void plotato_string_free(char *s);

/**
 * Render `fig` at `dpi` (`0.0` uses figure DPI) via the CPU rasterizer and apply
 * physiologically accurate CVD simulation (`cvd_type` in `0..=3`, `severity` in `[0.0, 1.0]`).
 *
 * @param fig Borrowed non-NULL figure handle.
 * @param cvd_type CVD discriminator (`PLOTATO_CVD_PROTANOPIA`..`PLOTATO_CVD_ACHROMATOPSIA`).
 * @param severity Simulation severity in `[0.0, 1.0]`.
 * @param dpi Output resolution in dots per inch (`0.0` uses the figure's configured DPI).
 * @param out_len Non-NULL output pointer receiving the PNG byte length on success.
 * @return Newly allocated PNG byte buffer owned by the caller (release via
 *   `plotato_bytes_free(ptr, *out_len)`), or `NULL` on error.
 */
uint8_t *plotato_figure_to_cvd_png(
    const PlotatoFigure *fig,
    int32_t cvd_type,
    double severity,
    double dpi,
    size_t *out_len
);

/**
 * Release a byte buffer returned by `plotato_figure_to_cvd_png()`. Safe no-op on `NULL` or `len == 0`.
 *
 * @param ptr Nullable byte buffer pointer previously returned by Plotato; invalid after return.
 * @param len Exact byte length previously written to `*out_len`.
 */
void plotato_bytes_free(uint8_t *ptr, size_t len);

/**
 * Simulate Color Vision Deficiency on a single sRGB `(r, g, b)` color.
 *
 * @param r Input sRGB red channel (`0..=255`).
 * @param g Input sRGB green channel (`0..=255`).
 * @param b Input sRGB blue channel (`0..=255`).
 * @param cvd_type CVD discriminator (`0=protanopia`, `1=deuteranopia`, `2=tritanopia`, `3=achromatopsia`).
 * @param severity Finite simulation severity in `[0.0, 1.0]`.
 * @param out_r Non-NULL output pointer receiving the simulated red channel.
 * @param out_g Non-NULL output pointer receiving the simulated green channel.
 * @param out_b Non-NULL output pointer receiving the simulated blue channel.
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param ax_idx Zero-based target subplot index.
 * @param capacity Fixed ring-buffer capacity in samples (`>= 1`).
 * @param window_width Sliding x-axis window width in data units (`<= 0.0` or `NaN` disables window clipping).
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (`NULL`/empty omits legend entry).
 * @param color Optional borrowed NUL-terminated UTF-8 line color (`NULL`/empty uses theme cycle).
 * @param linewidth Stroke width in points (`<= 0.0` or `NaN` uses theme default).
 * @param downsample Optional borrowed NUL-terminated UTF-8 downsampling method (`"minmax"`, `"lttb"`, `"none"`; `NULL` defaults to `"minmax"`).
 * @param max_points Per-frame rendered vertex budget (`0` defaults to `2048`).
 * @return Non-zero `stream_id` handle on success, or `0` on error.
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
 *
 * @param fig Non-NULL mutable figure handle owning `stream_id`.
 * @param stream_id Non-zero stream identifier returned by `plotato_add_stream_line()`.
 * @param x Horizontal sample coordinate.
 * @param y Vertical sample measurement.
 * @return `0` on success, or `-1` on error.
 */
int32_t plotato_stream_push(
    PlotatoFigure *fig,
    uint64_t stream_id,
    double x,
    double y
);

/**
 * Push `n` `(xs[i], ys[i])` samples into `stream_id`.
 *
 * @param fig Non-NULL mutable figure handle owning `stream_id`.
 * @param stream_id Non-zero stream identifier returned by `plotato_add_stream_line()`.
 * @param xs Borrowed array of `n` horizontal sample coordinates.
 * @param ys Borrowed array of `n` vertical sample measurements.
 * @param n Number of samples to push.
 * @return `0` on success, or `-1` on error.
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
 *
 * @param fig Non-NULL mutable figure handle owning `stream_id`.
 * @param stream_id Non-zero stream identifier returned by `plotato_add_stream_line()`.
 * @return `0` on success, or `-1` on error.
 */
int32_t plotato_stream_clear(
    PlotatoFigure *fig,
    uint64_t stream_id
);

/**
 * Sync all dirty streams into `fig`'s scene graph in-place.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param target_points Per-channel downsampling budget (`0` uses each stream's configured budget).
 * @return `1` if any axes bounds changed (layout dirty), `0` if synced without layout change, or `-1` on error.
 */
int32_t plotato_stream_sync(
    PlotatoFigure *fig,
    size_t target_points
);

/**
 * Sync all dirty streams into `fig` and return a UTF-8 JSON `StreamDeltaBatch` payload
 * for live desktop viewers and browser embed telemetry.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param target_points Per-channel downsampling budget (`0` uses each stream's configured budget).
 * @return Owned `PlotatoBuffer` containing UTF-8 JSON (release via `plotato_free_buffer()`),
 *   or `{ NULL, 0, 0 }` on error.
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
    /** Non-NULL borrowed NUL-terminated UTF-8 column name referenced by grammar aesthetics. */
    const char *name;
    /** Column storage discriminator: `0=f64`, `1=i64`, `2=utf8`, `3=bool`. */
    int32_t kind;
    /** Number of rows in this column. */
    size_t len;
    /** Borrowed `float64` buffer of length `len` when `kind == 0`; `NULL` otherwise. */
    const double *f64_data;
    /** Borrowed `int64` buffer of length `len` when `kind == 1`; `NULL` otherwise. */
    const int64_t *i64_data;
    /** Borrowed array of `len` nullable UTF-8 strings when `kind == 2`; `NULL` otherwise. */
    const char *const *str_data;
    /** Borrowed boolean byte buffer (`0=false`, non-zero=`true`) of length `len` when `kind == 3`; `NULL` otherwise. */
    const uint8_t *bool_data;
    /** Optional borrowed validity bitmap of length `len` (`NULL` = all valid; `0` = missing). */
    const uint8_t *valid_mask;
} PlotatoGrammarColumn;

/**
 * Compile a declarative grammar JSON specification and optional columnar buffers
 * into a `PlotatoFigure *`.
 *
 * @param spec_json Borrowed non-NULL NUL-terminated UTF-8 JSON grammar specification.
 * @param columns Optional borrowed array of `n_columns` typed column descriptors (`NULL` with `n_columns == 0` when `spec_json` embeds inline `"data"`).
 * @param n_columns Number of entries in `columns`.
 * @return Newly allocated `PlotatoFigure *` owned by the caller (release via
 *   `plotato_figure_free()`), or `NULL` on error.
 */
PlotatoFigure *plotato_grammar_build_figure(
    const char *spec_json,
    const PlotatoGrammarColumn *columns,
    size_t n_columns
);

/**
 * Compile and render a declarative grammar JSON specification and optional columnar
 * buffers directly to `"svg"`, `"pdf"`, `"png"`, `"png_cpu"`, `"html"`, `"embed_html"`,
 * or `"json"`.
 *
 * @param spec_json Borrowed non-NULL NUL-terminated UTF-8 JSON grammar specification.
 * @param columns Optional borrowed array of `n_columns` typed column descriptors (`NULL` if inline `"data"` is used).
 * @param n_columns Number of entries in `columns`.
 * @param format Optional borrowed NUL-terminated UTF-8 output format name (`NULL` defaults to `"svg"`).
 * @param dpi Output raster resolution in dots per inch (`0.0` uses the figure's configured DPI).
 * @return Owned `PlotatoBuffer` containing the rendered payload (release via
 *   `plotato_free_buffer()`), or `{ NULL, 0, 0 }` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param id Borrowed non-NULL NUL-terminated UTF-8 unique control identifier.
 * @param label Borrowed non-NULL NUL-terminated UTF-8 human-readable slider label.
 * @param min Minimum slider value.
 * @param max Maximum slider value (`max >= min`).
 * @param step Discrete slider increment (`> 0.0`).
 * @param value Initial slider value within `[min, max]`.
 * @param play_fps Playback transport speed in FPS (`<= 0.0` or `NaN` disables playback controls).
 * @param bindings_json Optional borrowed NUL-terminated UTF-8 JSON array of `ControlBinding` (`NULL` or `""` for no bindings).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param id Borrowed non-NULL NUL-terminated UTF-8 unique control identifier.
 * @param label Borrowed non-NULL NUL-terminated UTF-8 human-readable toggle label.
 * @param value Initial boolean state (non-zero for `true`, `0` for `false`).
 * @param bindings_json Optional borrowed NUL-terminated UTF-8 JSON array of `ControlBinding` (`NULL` or `""` for no bindings).
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param id Borrowed non-NULL NUL-terminated UTF-8 unique control identifier.
 * @param label Borrowed non-NULL NUL-terminated UTF-8 human-readable dropdown label.
 * @param options_json Borrowed non-NULL NUL-terminated UTF-8 JSON array of strings or `{"value", "label"}` objects.
 * @param selected Optional borrowed NUL-terminated UTF-8 initially selected option value (`NULL` or `""` defaults to first option).
 * @param bindings_json Optional borrowed NUL-terminated UTF-8 JSON array of `ControlBinding` (`NULL` or `""` for no bindings).
 * @return `0` on success, or `-1` on error.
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
 *
 * @param fig Non-NULL mutable figure handle.
 * @param track_json Borrowed non-NULL NUL-terminated UTF-8 JSON object encoding a `KeyframeTrackSpec`.
 * @return `0` on success, or `-1` on error.
 */
int32_t plotato_add_keyframes(
    PlotatoFigure *fig,
    const char *track_json
);

/**
 * Link interactive 2D pan/zoom across `axes_ids[0..n_axes]`.
 *
 * @param fig Non-NULL mutable figure handle.
 * @param id Optional borrowed NUL-terminated UTF-8 link group ID (`NULL` or `""` auto-generates a unique ID).
 * @param axes_ids Borrowed array of `n_axes` (`>= 2`) zero-based axes identifiers to link.
 * @param n_axes Number of linked axes.
 * @param link_x Non-zero to synchronize horizontal pan and zoom.
 * @param link_y Non-zero to synchronize vertical pan and zoom.
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param id Optional borrowed NUL-terminated UTF-8 camera link group ID (`NULL` or `""` auto-generates a unique ID).
 * @param axes_ids Borrowed array of `n_axes` (`>= 2`) zero-based 3D/Globe3D axes identifiers.
 * @param n_axes Number of linked 3D axes.
 * @param sync_distance Non-zero to synchronize camera zoom distance in addition to orbit angles.
 * @param sync_fov Non-zero to synchronize camera field-of-view across linked axes.
 * @return `0` on success, or `-1` on error.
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
 * @param fig Non-NULL mutable figure handle.
 * @param id Optional borrowed NUL-terminated UTF-8 brush identifier (`NULL` or `""` auto-generates an ID).
 * @param axes_ids Optional borrowed array of `n_axes` zero-based axes IDs (`NULL` with `n_axes == 0` applies to all 2D/Geo/WCS subplots).
 * @param n_axes Number of axes IDs in `axes_ids`.
 * @param default_mode Optional borrowed NUL-terminated UTF-8 brush tool (`"box"` or `"lasso"`; `NULL`/empty defaults to `"box"`).
 * @param linked Non-zero to highlight brushed records across all linked panels.
 * @param unselected_alpha Opacity applied to unselected points (`< 0.0` or `NaN` defaults to `0.20`).
 * @return `0` on success, or `-1` on error.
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
 *
 * @param fig Non-NULL mutable figure handle.
 * @param interactive_json Optional borrowed NUL-terminated UTF-8 JSON `InteractiveSpec` (`NULL` or `"null"` clears interactivity).
 * @return `0` on success, or `-1` on error.
 */
int32_t plotato_set_interactive_json(
    PlotatoFigure *fig,
    const char *interactive_json
);

/**
 * Serialize `fig`'s `InteractiveSpec` to UTF-8 JSON (or `"null"` when none is attached).
 *
 * @param fig Borrowed non-NULL figure handle.
 * @return Owned `PlotatoBuffer` containing UTF-8 JSON (NUL-terminated at `ptr[len]`,
 *   release via `plotato_free_buffer()`), or `{ NULL, 0, 0 }` on error.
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

/**
 * Attach a backend-agnostic 2D `DisplayList` decoded from UTF-8 JSON onto `axes_id`.
 *
 * Validates balanced clip push/pop commands, finite geometry coordinates, positive
 * text font sizes, and exact RGBA8 raster byte lengths before attaching the layer so
 * custom recipes render identically across SVG, PDF, Typst, CPU/WGPU raster, and HTML.
 * Pass `INT32_MIN` for `zorder` to use the default insertion-order z-order.
 *
 * @code
 * #include <stdint.h>
 * #include "plotato.h"
 *
 * PlotatoFigure *fig = plotato_figure_new(1, 1, 5.5, 4.0, 120.0);
 * const char *dl =
 *     "{\"commands\":[{\"Rect\":{\"rect\":{\"x\":1.0,\"y\":1.0,\"width\":3.0,\"height\":2.0},"
 *     "\"fill\":{\"color\":{\"r\":0.15,\"g\":0.39,\"b\":0.92,\"a\":1.0},\"alpha\":0.8},"
 *     "\"stroke\":{\"color\":{\"r\":0.1,\"g\":0.1,\"b\":0.1,\"a\":1.0},\"width_pt\":1.0}}}]}";
 * plotato_add_display_list_json(fig, 0, dl, "Custom Recipe", "#2563eb", INT32_MIN);
 * plotato_figure_free(fig);
 * @endcode
 *
 * @param fig Target mutable figure handle created by `plotato_figure_new`.
 * @param axes_id Zero-based target axes identifier within `fig`.
 * @param display_list_json Non-NULL borrowed NUL-terminated UTF-8 JSON `DisplayList` payload.
 * @param label Optional borrowed NUL-terminated UTF-8 legend label (may be `NULL`).
 * @param legend_color Optional borrowed NUL-terminated UTF-8 hex/named legend swatch color (may be `NULL`).
 * @param zorder Explicit drawing z-order, or `INT32_MIN` for automatic insertion order.
 * @return `0` on success, or `-1` on validation/decoding error (inspect via `plotato_last_error`).
 */
int32_t plotato_add_display_list_json(
    PlotatoFigure *fig,
    uint32_t axes_id,
    const char *display_list_json,
    const char *label,
    const char *legend_color,
    int32_t zorder
);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* PLOTATO_H */
