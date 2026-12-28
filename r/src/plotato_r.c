#define R_NO_REMAP
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>

#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "plotato.h"

/* =========================================================================
 * Shared Conversion & Safety Helpers
 * ========================================================================= */

static SEXP plotato_fig_tag(void) {
    return Rf_install("plotato_figure_ptr");
}

static void plotato_r_stop(const char *fallback) {
    const char *err = plotato_last_error();
    char buf[1024];
    if (err != NULL && err[0] != '\0') {
        size_t n = strlen(err);
        if (n >= sizeof(buf)) {
            n = sizeof(buf) - 1;
        }
        memcpy(buf, err, n);
        buf[n] = '\0';
        Rf_error("plotato: %s", buf);
    }
    Rf_error("plotato: %s", fallback);
}

static void plotato_r_figure_finalizer(SEXP ptr) {
    PlotatoFigure *fig = (PlotatoFigure *) R_ExternalPtrAddr(ptr);
    if (fig != NULL) {
        plotato_figure_free(fig);
        R_ClearExternalPtr(ptr);
    }
}

static SEXP plotato_r_wrap_figure(PlotatoFigure *fig) {
    if (fig == NULL) {
        plotato_r_stop("failed to construct figure");
    }
    SEXP ptr = PROTECT(R_MakeExternalPtr((void *) fig, plotato_fig_tag(), R_NilValue));
    R_RegisterCFinalizerEx(ptr, plotato_r_figure_finalizer, TRUE);
    UNPROTECT(1);
    return ptr;
}

static PlotatoFigure *plotato_r_unwrap_figure(SEXP ptr) {
    if (TYPEOF(ptr) != EXTPTRSXP || R_ExternalPtrTag(ptr) != plotato_fig_tag()) {
        Rf_error("plotato: expected a valid plotato_figure external pointer");
    }
    PlotatoFigure *fig = (PlotatoFigure *) R_ExternalPtrAddr(ptr);
    if (fig == NULL) {
        Rf_error("plotato: figure pointer is null or has already been freed");
    }
    return fig;
}

static const char *plotato_r_opt_string(SEXP s) {
    if (s == R_NilValue) {
        return NULL;
    }
    if (TYPEOF(s) != STRSXP || Rf_length(s) != 1) {
        Rf_error("plotato: expected NULL or a length-1 character string");
    }
    SEXP elt = STRING_ELT(s, 0);
    if (elt == NA_STRING) {
        return NULL;
    }
    return Rf_translateCharUTF8(elt);
}

static const char *plotato_r_req_string(SEXP s, const char *name) {
    const char *v = plotato_r_opt_string(s);
    if (v == NULL) {
        Rf_error("plotato: `%s` must be a non-NA length-1 character string", name);
    }
    return v;
}

static uint32_t plotato_r_axis_index(SEXP s_ax) {
    int ax = Rf_asInteger(s_ax);
    if (ax == NA_INTEGER || ax < 0) {
        Rf_error("plotato: axis index must be a non-negative integer");
    }
    return (uint32_t) ax;
}

static double plotato_r_opt_zero(SEXP s) {
    if (s == R_NilValue) {
        return 0.0;
    }
    double v = Rf_asReal(s);
    return (ISNA(v) || ISNAN(v)) ? 0.0 : v;
}

static double plotato_r_opt_nan(SEXP s) {
    if (s == R_NilValue) {
        return R_NaN;
    }
    double v = Rf_asReal(s);
    return (ISNA(v) || ISNAN(v)) ? R_NaN : v;
}

static size_t plotato_r_opt_size(SEXP s, const char *name) {
    if (s == R_NilValue) {
        return 0;
    }
    double v = Rf_asReal(s);
    if (ISNA(v) || ISNAN(v)) {
        return 0;
    }
    if (!R_FINITE(v) || v < 0.0) {
        Rf_error("plotato: `%s` must be a non-negative finite integer", name);
    }
    return (size_t) v;
}

static uint64_t plotato_r_u64_scalar(SEXP s, const char *name) {
    double v = Rf_asReal(s);
    if (ISNA(v) || ISNAN(v) || !R_FINITE(v) || v < 0.0) {
        Rf_error("plotato: `%s` must be a non-negative finite integer", name);
    }
    return (uint64_t) v;
}

static int32_t plotato_r_flag(SEXP s) {
    return Rf_asLogical(s) == TRUE ? 1 : 0;
}

static const char *const *plotato_r_str_array(
    SEXP s,
    R_xlen_t expected_len,
    bool allow_null_elts,
    const char *name
) {
    if (s == R_NilValue) {
        return NULL;
    }
    if (TYPEOF(s) != STRSXP) {
        Rf_error("plotato: `%s` must be a character vector", name);
    }
    R_xlen_t n = Rf_xlength(s);
    if (expected_len >= 0 && n != expected_len) {
        Rf_error("plotato: `%s` length (%lld) does not match expected (%lld)",
                 name, (long long) n, (long long) expected_len);
    }
    if (n == 0) {
        return NULL;
    }
    const char **arr = (const char **) R_alloc((size_t) n, sizeof(const char *));
    for (R_xlen_t i = 0; i < n; i++) {
        SEXP elt = STRING_ELT(s, i);
        if (elt == NA_STRING) {
            arr[i] = allow_null_elts ? NULL : "";
        } else {
            arr[i] = Rf_translateCharUTF8(elt);
        }
    }
    return (const char *const *) arr;
}

static const size_t *plotato_r_size_array(SEXP s, R_xlen_t *out_len, const char *name) {
    SEXP rv = PROTECT(Rf_coerceVector(s, REALSXP));
    R_xlen_t n = Rf_xlength(rv);
    if (out_len != NULL) {
        *out_len = n;
    }
    size_t *arr = NULL;
    if (n > 0) {
        arr = (size_t *) R_alloc((size_t) n, sizeof(size_t));
        const double *p = REAL(rv);
        for (R_xlen_t i = 0; i < n; i++) {
            if (ISNA(p[i]) || ISNAN(p[i]) || !R_FINITE(p[i]) || p[i] < 0.0) {
                UNPROTECT(1);
                Rf_error("plotato: `%s` must contain non-negative finite integers", name);
            }
            arr[i] = (size_t) p[i];
        }
    }
    UNPROTECT(1);
    return arr;
}

static const int32_t *plotato_r_i32_array(SEXP s, R_xlen_t expected_len, const char *name) {
    SEXP iv = PROTECT(Rf_coerceVector(s, INTSXP));
    R_xlen_t n = Rf_xlength(iv);
    if (expected_len >= 0 && n != expected_len) {
        UNPROTECT(1);
        Rf_error("plotato: `%s` length (%lld) does not match expected (%lld)",
                 name, (long long) n, (long long) expected_len);
    }
    int32_t *arr = NULL;
    if (n > 0) {
        arr = (int32_t *) R_alloc((size_t) n, sizeof(int32_t));
        const int *p = INTEGER(iv);
        for (R_xlen_t i = 0; i < n; i++) {
            if (p[i] == NA_INTEGER) {
                UNPROTECT(1);
                Rf_error("plotato: `%s` must not contain NA integers", name);
            }
            arr[i] = (int32_t) p[i];
        }
    }
    UNPROTECT(1);
    return arr;
}

static const uint32_t *plotato_r_u32_array(SEXP s, R_xlen_t expected_len, const char *name) {
    SEXP iv = PROTECT(Rf_coerceVector(s, INTSXP));
    R_xlen_t n = Rf_xlength(iv);
    if (expected_len >= 0 && n != expected_len) {
        UNPROTECT(1);
        Rf_error("plotato: `%s` length (%lld) does not match expected (%lld)",
                 name, (long long) n, (long long) expected_len);
    }
    uint32_t *arr = NULL;
    if (n > 0) {
        arr = (uint32_t *) R_alloc((size_t) n, sizeof(uint32_t));
        const int *p = INTEGER(iv);
        for (R_xlen_t i = 0; i < n; i++) {
            if (p[i] == NA_INTEGER || p[i] < 0) {
                UNPROTECT(1);
                Rf_error("plotato: `%s` must contain non-negative integers", name);
            }
            arr[i] = (uint32_t) p[i];
        }
    }
    UNPROTECT(1);
    return arr;
}

static const uint64_t *plotato_r_u64_array(SEXP s, R_xlen_t *out_len, const char *name) {
    SEXP rv = PROTECT(Rf_coerceVector(s, REALSXP));
    R_xlen_t n = Rf_xlength(rv);
    if (out_len != NULL) {
        *out_len = n;
    }
    uint64_t *arr = NULL;
    if (n > 0) {
        arr = (uint64_t *) R_alloc((size_t) n, sizeof(uint64_t));
        const double *p = REAL(rv);
        for (R_xlen_t i = 0; i < n; i++) {
            if (ISNA(p[i]) || ISNAN(p[i]) || !R_FINITE(p[i]) || p[i] < 0.0) {
                UNPROTECT(1);
                Rf_error("plotato: `%s` must contain non-negative finite integers", name);
            }
            arr[i] = (uint64_t) p[i];
        }
    }
    UNPROTECT(1);
    return arr;
}

static SEXP plotato_r_buffer_to_utf8(PlotatoBuffer buf, const char *fallback) {
    if (buf.ptr == NULL) {
        plotato_r_stop(fallback);
    }
    if (buf.len > (size_t) INT_MAX) {
        plotato_free_buffer(buf);
        Rf_error("plotato: output buffer exceeds maximum R string length");
    }
    SEXP out = PROTECT(Rf_allocVector(STRSXP, 1));
    SET_STRING_ELT(out, 0, Rf_mkCharLenCE((const char *) buf.ptr, (int) buf.len, CE_UTF8));
    plotato_free_buffer(buf);
    UNPROTECT(1);
    return out;
}

static SEXP plotato_r_buffer_to_raw(PlotatoBuffer buf, const char *fallback) {
    if (buf.ptr == NULL) {
        plotato_r_stop(fallback);
    }
    R_xlen_t len = (R_xlen_t) buf.len;
    SEXP out = PROTECT(Rf_allocVector(RAWSXP, len));
    if (buf.len > 0) {
        memcpy(RAW(out), buf.ptr, buf.len);
    }
    plotato_free_buffer(buf);
    UNPROTECT(1);
    return out;
}

/* =========================================================================
 * Core Figure Lifecycle, Styling, Series, Guides & Rendering
 * ========================================================================= */

static SEXP c_plotato_figure_new(
    SEXP s_nrows,
    SEXP s_ncols,
    SEXP s_width,
    SEXP s_height,
    SEXP s_dpi
) {
    int nrows = Rf_asInteger(s_nrows);
    int ncols = Rf_asInteger(s_ncols);
    if (nrows == NA_INTEGER || nrows <= 0 || ncols == NA_INTEGER || ncols <= 0) {
        Rf_error("plotato: nrows and ncols must be positive integers");
    }
    double width = plotato_r_opt_zero(s_width);
    double height = plotato_r_opt_zero(s_height);
    double dpi = plotato_r_opt_zero(s_dpi);

    PlotatoFigure *fig = plotato_figure_new(
        (uint32_t) nrows,
        (uint32_t) ncols,
        width,
        height,
        dpi
    );
    return plotato_r_wrap_figure(fig);
}

static SEXP c_plotato_figure_from_json(SEXP s_json) {
    const char *json = plotato_r_req_string(s_json, "json");
    PlotatoFigure *fig = plotato_figure_from_json(json);
    return plotato_r_wrap_figure(fig);
}

static SEXP c_plotato_figure_to_json(SEXP s_fig) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    PlotatoBuffer buf = plotato_figure_to_json(fig);
    return plotato_r_buffer_to_utf8(buf, "failed to serialize figure to JSON");
}

static SEXP c_plotato_figure_apply_patch(SEXP s_fig, SEXP s_patch) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    const char *patch = plotato_r_req_string(s_patch, "patch_json");
    if (plotato_figure_apply_patch(fig, patch) != 0) {
        plotato_r_stop("failed to apply JSON patch");
    }
    return R_NilValue;
}

static SEXP c_plotato_set_theme(SEXP s_fig, SEXP s_theme) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    const char *theme = plotato_r_req_string(s_theme, "theme");
    if (plotato_set_theme(fig, theme) != 0) {
        plotato_r_stop("failed to set theme");
    }
    return R_NilValue;
}

static SEXP c_plotato_figure_set_suptitle(SEXP s_fig, SEXP s_suptitle) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    const char *suptitle = plotato_r_opt_string(s_suptitle);
    if (plotato_figure_set_suptitle(fig, suptitle) != 0) {
        plotato_r_stop("failed to set suptitle");
    }
    return R_NilValue;
}

static SEXP c_plotato_figure_set_spacing(SEXP s_fig, SEXP s_wspace, SEXP s_hspace) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    if (plotato_figure_set_spacing(fig, Rf_asReal(s_wspace), Rf_asReal(s_hspace)) != 0) {
        plotato_r_stop("failed to set figure spacing");
    }
    return R_NilValue;
}

static SEXP c_plotato_apply_journal_preset(
    SEXP s_fig,
    SEXP s_name,
    SEXP s_columns,
    SEXP s_aspect
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    const char *name = plotato_r_req_string(s_name, "name");
    if (plotato_apply_journal_preset(fig, name, Rf_asReal(s_columns), Rf_asReal(s_aspect)) != 0) {
        plotato_r_stop("failed to apply journal preset");
    }
    return R_NilValue;
}

static SEXP c_plotato_register_font_file(SEXP s_path) {
    const char *path = plotato_r_req_string(s_path, "path");
    int32_t rc = plotato_register_font_file(path);
    if (rc < 0) {
        plotato_r_stop("failed to register font file");
    }
    return Rf_ScalarInteger((int) rc);
}

static SEXP c_plotato_register_font_dir(SEXP s_dir) {
    const char *dir = plotato_r_req_string(s_dir, "dir");
    int32_t rc = plotato_register_font_dir(dir);
    if (rc < 0) {
        plotato_r_stop("failed to register font directory");
    }
    return Rf_ScalarInteger((int) rc);
}

static SEXP c_plotato_add_line_styled(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_x,
    SEXP s_y,
    SEXP s_label,
    SEXP s_color,
    SEXP s_linewidth,
    SEXP s_linestyle,
    SEXP s_marker,
    SEXP s_alpha,
    SEXP s_step
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);

    SEXP rx = PROTECT(Rf_coerceVector(s_x, REALSXP));
    SEXP ry = PROTECT(Rf_coerceVector(s_y, REALSXP));
    R_xlen_t nx = Rf_xlength(rx);
    if (nx != Rf_xlength(ry)) {
        UNPROTECT(2);
        Rf_error("plotato: x and y must have the same length");
    }

    PlotatoLineOpts opts;
    opts.linestyle = plotato_r_opt_string(s_linestyle);
    opts.marker = plotato_r_opt_string(s_marker);
    opts.alpha = plotato_r_opt_zero(s_alpha);
    opts.step = plotato_r_opt_string(s_step);

    int32_t rc = plotato_add_line_styled(
        fig,
        ax,
        REAL(rx),
        REAL(ry),
        (size_t) nx,
        plotato_r_opt_string(s_label),
        plotato_r_opt_string(s_color),
        plotato_r_opt_zero(s_linewidth),
        &opts
    );
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to add line series");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_scatter_styled(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_x,
    SEXP s_y,
    SEXP s_size,
    SEXP s_label,
    SEXP s_color,
    SEXP s_marker,
    SEXP s_alpha,
    SEXP s_c_values,
    SEXP s_cmap
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);

    SEXP rx = PROTECT(Rf_coerceVector(s_x, REALSXP));
    SEXP ry = PROTECT(Rf_coerceVector(s_y, REALSXP));
    int nprot = 2;

    R_xlen_t nx = Rf_xlength(rx);
    if (nx != Rf_xlength(ry)) {
        UNPROTECT(nprot);
        Rf_error("plotato: x and y must have the same length");
    }

    const double *c_ptr = NULL;
    if (s_c_values != R_NilValue) {
        SEXP rc_vals = PROTECT(Rf_coerceVector(s_c_values, REALSXP));
        nprot++;
        if (Rf_xlength(rc_vals) != nx) {
            UNPROTECT(nprot);
            Rf_error("plotato: c values must have the same length as x and y");
        }
        c_ptr = REAL(rc_vals);
    }

    PlotatoScatterOpts opts;
    opts.marker = plotato_r_opt_string(s_marker);
    opts.alpha = plotato_r_opt_zero(s_alpha);
    opts.c_values = c_ptr;
    opts.cmap = plotato_r_opt_string(s_cmap);

    int32_t rc = plotato_add_scatter_styled(
        fig,
        ax,
        REAL(rx),
        REAL(ry),
        (size_t) nx,
        plotato_r_opt_zero(s_size),
        plotato_r_opt_string(s_label),
        plotato_r_opt_string(s_color),
        &opts
    );
    UNPROTECT(nprot);
    if (rc != 0) {
        plotato_r_stop("failed to add scatter series");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_bar_styled(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_x,
    SEXP s_h,
    SEXP s_width,
    SEXP s_label,
    SEXP s_color,
    SEXP s_horizontal,
    SEXP s_bottoms,
    SEXP s_hatch,
    SEXP s_cat_labels
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);

    SEXP rx = PROTECT(Rf_coerceVector(s_x, REALSXP));
    SEXP rh = PROTECT(Rf_coerceVector(s_h, REALSXP));
    int nprot = 2;

    R_xlen_t nx = Rf_xlength(rx);
    if (nx != Rf_xlength(rh)) {
        UNPROTECT(nprot);
        Rf_error("plotato: x and height must have the same length");
    }

    const double *bottoms_ptr = NULL;
    if (s_bottoms != R_NilValue) {
        SEXP rb = PROTECT(Rf_coerceVector(s_bottoms, REALSXP));
        nprot++;
        if (Rf_xlength(rb) != nx) {
            UNPROTECT(nprot);
            Rf_error("plotato: bottoms must have the same length as x");
        }
        bottoms_ptr = REAL(rb);
    }

    const char *const *cats_ptr = plotato_r_str_array(s_cat_labels, nx, false, "category_labels");

    PlotatoBarOpts opts;
    opts.horizontal = plotato_r_flag(s_horizontal);
    opts.bottoms = bottoms_ptr;
    opts.hatch = plotato_r_opt_string(s_hatch);
    opts.category_labels = cats_ptr;

    int32_t rc = plotato_add_bar_styled(
        fig,
        ax,
        REAL(rx),
        REAL(rh),
        (size_t) nx,
        plotato_r_opt_zero(s_width),
        plotato_r_opt_string(s_label),
        plotato_r_opt_string(s_color),
        &opts
    );
    UNPROTECT(nprot);
    if (rc != 0) {
        plotato_r_stop("failed to add bar series");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_hist(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_values,
    SEXP s_bins,
    SEXP s_density,
    SEXP s_label,
    SEXP s_color
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);

    SEXP rv = PROTECT(Rf_coerceVector(s_values, REALSXP));
    int bins_i = Rf_asInteger(s_bins);
    if (bins_i == NA_INTEGER || bins_i < 0) {
        UNPROTECT(1);
        Rf_error("plotato: bins must be a non-negative integer");
    }

    int32_t rc = plotato_add_hist(
        fig,
        ax,
        REAL(rv),
        (size_t) Rf_xlength(rv),
        (size_t) bins_i,
        plotato_r_flag(s_density),
        plotato_r_opt_string(s_label),
        plotato_r_opt_string(s_color)
    );
    UNPROTECT(1);
    if (rc != 0) {
        plotato_r_stop("failed to add histogram series");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_heatmap_styled(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_z,
    SEXP s_nrows,
    SEXP s_ncols,
    SEXP s_cmap,
    SEXP s_vmin,
    SEXP s_vmax,
    SEXP s_extent,
    SEXP s_origin_lower,
    SEXP s_interpolation
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);

    int nrows = Rf_asInteger(s_nrows);
    int ncols = Rf_asInteger(s_ncols);
    if (nrows == NA_INTEGER || nrows <= 0 || ncols == NA_INTEGER || ncols <= 0) {
        Rf_error("plotato: heatmap nrows and ncols must be positive integers");
    }

    SEXP rz = PROTECT(Rf_coerceVector(s_z, REALSXP));
    int nprot = 1;
    size_t expected = (size_t) nrows * (size_t) ncols;
    if ((size_t) Rf_xlength(rz) != expected) {
        UNPROTECT(nprot);
        Rf_error("plotato: heatmap data length does not match nrows * ncols");
    }

    PlotatoHeatmapOpts opts;
    opts.vmin = Rf_asReal(s_vmin);
    opts.vmax = Rf_asReal(s_vmax);
    opts.has_extent = 0;
    opts.extent[0] = 0.0;
    opts.extent[1] = 0.0;
    opts.extent[2] = 0.0;
    opts.extent[3] = 0.0;
    if (s_extent != R_NilValue) {
        SEXP rext = PROTECT(Rf_coerceVector(s_extent, REALSXP));
        nprot++;
        if (Rf_xlength(rext) != 4) {
            UNPROTECT(nprot);
            Rf_error("plotato: extent must be NULL or a numeric vector of length 4");
        }
        opts.has_extent = 1;
        for (int i = 0; i < 4; i++) {
            opts.extent[i] = REAL(rext)[i];
        }
    }
    opts.origin_lower = plotato_r_flag(s_origin_lower);
    opts.interpolation = plotato_r_opt_string(s_interpolation);

    int32_t rc = plotato_add_heatmap_styled(
        fig,
        ax,
        REAL(rz),
        (size_t) nrows,
        (size_t) ncols,
        plotato_r_opt_string(s_cmap),
        &opts
    );
    UNPROTECT(nprot);
    if (rc != 0) {
        plotato_r_stop("failed to add heatmap series");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_errorbar(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_x,
    SEXP s_y,
    SEXP s_yerr,
    SEXP s_label,
    SEXP s_color,
    SEXP s_linewidth
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);

    SEXP rx = PROTECT(Rf_coerceVector(s_x, REALSXP));
    SEXP ry = PROTECT(Rf_coerceVector(s_y, REALSXP));
    int nprot = 2;

    R_xlen_t nx = Rf_xlength(rx);
    if (Rf_xlength(ry) != nx) {
        UNPROTECT(nprot);
        Rf_error("plotato: x and y must have the same length");
    }

    const double *yerr_ptr = NULL;
    if (s_yerr != R_NilValue) {
        SEXP ryerr = PROTECT(Rf_coerceVector(s_yerr, REALSXP));
        nprot++;
        if (Rf_xlength(ryerr) != nx) {
            UNPROTECT(nprot);
            Rf_error("plotato: yerr must have the same length as x and y");
        }
        yerr_ptr = REAL(ryerr);
    }

    int32_t rc = plotato_add_errorbar(
        fig,
        ax,
        REAL(rx),
        REAL(ry),
        yerr_ptr,
        (size_t) nx,
        plotato_r_opt_string(s_label),
        plotato_r_opt_string(s_color),
        plotato_r_opt_zero(s_linewidth)
    );
    UNPROTECT(nprot);
    if (rc != 0) {
        plotato_r_stop("failed to add errorbar series");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_fill_between(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_x,
    SEXP s_y1,
    SEXP s_y2,
    SEXP s_label,
    SEXP s_color,
    SEXP s_alpha
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);

    SEXP rx = PROTECT(Rf_coerceVector(s_x, REALSXP));
    SEXP ry1 = PROTECT(Rf_coerceVector(s_y1, REALSXP));
    int nprot = 2;

    R_xlen_t nx = Rf_xlength(rx);
    if (Rf_xlength(ry1) != nx) {
        UNPROTECT(nprot);
        Rf_error("plotato: x and y1 must have the same length");
    }

    const double *y2_ptr = NULL;
    if (s_y2 != R_NilValue) {
        SEXP ry2 = PROTECT(Rf_coerceVector(s_y2, REALSXP));
        nprot++;
        if (Rf_xlength(ry2) != nx) {
            UNPROTECT(nprot);
            Rf_error("plotato: y2 must have the same length as x and y1");
        }
        y2_ptr = REAL(ry2);
    }

    int32_t rc = plotato_add_fill_between(
        fig,
        ax,
        REAL(rx),
        REAL(ry1),
        y2_ptr,
        (size_t) nx,
        plotato_r_opt_string(s_label),
        plotato_r_opt_string(s_color),
        plotato_r_opt_zero(s_alpha)
    );
    UNPROTECT(nprot);
    if (rc != 0) {
        plotato_r_stop("failed to add fill_between series");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_contour(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_x,
    SEXP s_y,
    SEXP s_z,
    SEXP s_nrows,
    SEXP s_ncols,
    SEXP s_levels,
    SEXP s_n_levels,
    SEXP s_filled,
    SEXP s_extend,
    SEXP s_cmap,
    SEXP s_alpha
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);

    int nrows = Rf_asInteger(s_nrows);
    int ncols = Rf_asInteger(s_ncols);
    if (nrows == NA_INTEGER || nrows <= 0 || ncols == NA_INTEGER || ncols <= 0) {
        Rf_error("plotato: contour nrows and ncols must be positive integers");
    }

    SEXP rx = PROTECT(Rf_coerceVector(s_x, REALSXP));
    SEXP ry = PROTECT(Rf_coerceVector(s_y, REALSXP));
    SEXP rz = PROTECT(Rf_coerceVector(s_z, REALSXP));
    int nprot = 3;

    if (Rf_xlength(rx) != (R_xlen_t) ncols || Rf_xlength(ry) != (R_xlen_t) nrows ||
        (size_t) Rf_xlength(rz) != (size_t) nrows * (size_t) ncols) {
        UNPROTECT(nprot);
        Rf_error("plotato: contour dimensions do not match x, y, and z");
    }

    const double *levels_ptr = NULL;
    size_t n_levels = 0;
    if (s_levels != R_NilValue) {
        SEXP rl = PROTECT(Rf_coerceVector(s_levels, REALSXP));
        nprot++;
        levels_ptr = REAL(rl);
        n_levels = (size_t) Rf_xlength(rl);
    } else {
        int nl = Rf_asInteger(s_n_levels);
        if (nl != NA_INTEGER && nl > 0) {
            n_levels = (size_t) nl;
        }
    }

    int32_t rc = plotato_add_contour(
        fig,
        ax,
        REAL(rx),
        REAL(ry),
        REAL(rz),
        (size_t) nrows,
        (size_t) ncols,
        levels_ptr,
        n_levels,
        plotato_r_flag(s_filled),
        plotato_r_opt_string(s_extend),
        plotato_r_opt_string(s_cmap),
        plotato_r_opt_zero(s_alpha)
    );
    UNPROTECT(nprot);
    if (rc != 0) {
        plotato_r_stop("failed to add contour series");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_annotation(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_text,
    SEXP s_x,
    SEXP s_y,
    SEXP s_fontsize,
    SEXP s_color
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    const char *text = plotato_r_req_string(s_text, "text");

    if (plotato_add_annotation(
            fig, ax, text, Rf_asReal(s_x), Rf_asReal(s_y),
            plotato_r_opt_zero(s_fontsize), plotato_r_opt_string(s_color)
        ) != 0) {
        plotato_r_stop("failed to add annotation");
    }
    return R_NilValue;
}

static SEXP c_plotato_format_axes(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_title,
    SEXP s_xlabel,
    SEXP s_ylabel
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (plotato_format_axes(
            fig,
            ax,
            plotato_r_opt_string(s_title),
            plotato_r_opt_string(s_xlabel),
            plotato_r_opt_string(s_ylabel)
        ) != 0) {
        plotato_r_stop("failed to format axes");
    }
    return R_NilValue;
}

static SEXP c_plotato_set_axes_limits(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_xmin,
    SEXP s_xmax,
    SEXP s_ymin,
    SEXP s_ymax
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (plotato_set_axes_limits(
            fig,
            ax,
            Rf_asReal(s_xmin),
            Rf_asReal(s_xmax),
            Rf_asReal(s_ymin),
            Rf_asReal(s_ymax)
        ) != 0) {
        plotato_r_stop("failed to set axes limits");
    }
    return R_NilValue;
}

static SEXP c_plotato_set_axes_spine_bounds(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_xlo,
    SEXP s_xhi,
    SEXP s_ylo,
    SEXP s_yhi
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (plotato_set_axes_spine_bounds(
            fig,
            ax,
            Rf_asReal(s_xlo),
            Rf_asReal(s_xhi),
            Rf_asReal(s_ylo),
            Rf_asReal(s_yhi)
        ) != 0) {
        plotato_r_stop("failed to set spine bounds");
    }
    return R_NilValue;
}

static SEXP c_plotato_set_axes_scale(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_xscale,
    SEXP s_yscale
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (plotato_set_axes_scale(
            fig,
            ax,
            plotato_r_opt_string(s_xscale),
            plotato_r_opt_string(s_yscale)
        ) != 0) {
        plotato_r_stop("failed to set axes scale");
    }
    return R_NilValue;
}

static SEXP c_plotato_set_axes_grid(SEXP s_fig, SEXP s_ax, SEXP s_visible) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (plotato_set_axes_grid(fig, ax, plotato_r_flag(s_visible)) != 0) {
        plotato_r_stop("failed to set axes grid");
    }
    return R_NilValue;
}

static SEXP c_plotato_set_axes_inbounds(SEXP s_fig, SEXP s_ax, SEXP s_inbounds) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (plotato_set_axes_inbounds(fig, ax, plotato_r_flag(s_inbounds)) != 0) {
        plotato_r_stop("failed to set axes inbounds");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_legend(SEXP s_fig, SEXP s_ax, SEXP s_loc) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (plotato_add_legend(fig, ax, plotato_r_opt_string(s_loc)) != 0) {
        plotato_r_stop("failed to add legend");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_colorbar(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_side,
    SEXP s_cmap,
    SEXP s_vmin,
    SEXP s_vmax,
    SEXP s_label
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (plotato_add_colorbar(
            fig,
            ax,
            plotato_r_opt_string(s_side),
            plotato_r_opt_string(s_cmap),
            Rf_asReal(s_vmin),
            Rf_asReal(s_vmax),
            plotato_r_opt_string(s_label)
        ) != 0) {
        plotato_r_stop("failed to add colorbar");
    }
    return R_NilValue;
}

static SEXP plotato_r_compose(SEXP s_figs, SEXP s_ratios, bool horizontal) {
    if (TYPEOF(s_figs) != VECSXP) {
        Rf_error("plotato: figures must be passed as a list");
    }
    R_xlen_t n = Rf_xlength(s_figs);
    if (n <= 0) {
        Rf_error("plotato: at least one figure is required for composition");
    }

    const PlotatoFigure **ptrs =
        (const PlotatoFigure **) R_alloc((size_t) n, sizeof(const PlotatoFigure *));
    for (R_xlen_t i = 0; i < n; i++) {
        SEXP elt = VECTOR_ELT(s_figs, i);
        ptrs[i] = (elt == R_NilValue) ? NULL : plotato_r_unwrap_figure(elt);
    }

    int nprot = 0;
    const double *ratios_ptr = NULL;
    if (s_ratios != R_NilValue) {
        SEXP rr = PROTECT(Rf_coerceVector(s_ratios, REALSXP));
        nprot++;
        if (Rf_xlength(rr) != n) {
            UNPROTECT(nprot);
            Rf_error("plotato: ratios must have the same length as figures");
        }
        ratios_ptr = REAL(rr);
    }

    PlotatoFigure *out = horizontal
        ? plotato_compose_h(ptrs, (size_t) n, ratios_ptr)
        : plotato_compose_v(ptrs, (size_t) n, ratios_ptr);
    if (nprot > 0) {
        UNPROTECT(nprot);
    }
    return plotato_r_wrap_figure(out);
}

static SEXP c_plotato_compose_h(SEXP s_figs, SEXP s_width_ratios) {
    return plotato_r_compose(s_figs, s_width_ratios, true);
}

static SEXP c_plotato_compose_v(SEXP s_figs, SEXP s_height_ratios) {
    return plotato_r_compose(s_figs, s_height_ratios, false);
}

static SEXP c_plotato_figure_check_json(
    SEXP s_fig,
    SEXP s_journal,
    SEXP s_check_cvd,
    SEXP s_min_font_pt
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    const char *journal = plotato_r_opt_string(s_journal);
    bool check_cvd = Rf_asLogical(s_check_cvd) == TRUE;
    double min_font_pt = plotato_r_opt_zero(s_min_font_pt);

    char *json = plotato_figure_check_json(fig, journal, check_cvd, min_font_pt);
    if (json == NULL) {
        plotato_r_stop("failed to run publication check");
    }
    SEXP out = PROTECT(Rf_allocVector(STRSXP, 1));
    SET_STRING_ELT(out, 0, Rf_mkCharCE(json, CE_UTF8));
    plotato_string_free(json);
    UNPROTECT(1);
    return out;
}

static SEXP c_plotato_figure_to_cvd_png(
    SEXP s_fig,
    SEXP s_cvd_type,
    SEXP s_severity,
    SEXP s_dpi
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    int cvd_type = Rf_asInteger(s_cvd_type);
    double severity = Rf_asReal(s_severity);
    double dpi = plotato_r_opt_zero(s_dpi);

    size_t out_len = 0;
    uint8_t *bytes = plotato_figure_to_cvd_png(
        fig, (int32_t) cvd_type, severity, dpi, &out_len
    );
    if (bytes == NULL) {
        plotato_r_stop("failed to render CVD PNG");
    }
    SEXP out = PROTECT(Rf_allocVector(RAWSXP, (R_xlen_t) out_len));
    if (out_len > 0) {
        memcpy(RAW(out), bytes, out_len);
    }
    plotato_bytes_free(bytes, out_len);
    UNPROTECT(1);
    return out;
}

static SEXP c_plotato_render_svg(SEXP s_fig) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    PlotatoBuffer buf = plotato_render_svg(fig);
    return plotato_r_buffer_to_utf8(buf, "failed to render SVG");
}

static SEXP c_plotato_render_pdf(SEXP s_fig) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    PlotatoBuffer buf = plotato_render_pdf(fig);
    return plotato_r_buffer_to_raw(buf, "failed to render PDF");
}

static SEXP c_plotato_render_png(SEXP s_fig, SEXP s_dpi, SEXP s_cpu) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    double dpi = plotato_r_opt_zero(s_dpi);
    bool use_cpu = Rf_asLogical(s_cpu) == TRUE;
    PlotatoBuffer buf = use_cpu
        ? plotato_render_png_cpu(fig, dpi)
        : plotato_render_png(fig, dpi);
    return plotato_r_buffer_to_raw(buf, "failed to render PNG");
}

static SEXP c_plotato_render_tiff(
    SEXP s_fig,
    SEXP s_dpi,
    SEXP s_compression,
    SEXP s_alpha,
    SEXP s_cpu
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    double dpi = plotato_r_opt_zero(s_dpi);
    const char *compression = plotato_r_opt_string(s_compression);
    bool include_alpha = Rf_asLogical(s_alpha) == TRUE;
    bool use_cpu = Rf_asLogical(s_cpu) == TRUE;
    PlotatoBuffer buf = use_cpu
        ? plotato_render_tiff_cpu(fig, dpi, compression, include_alpha)
        : plotato_render_tiff(fig, dpi, compression, include_alpha);
    return plotato_r_buffer_to_raw(buf, "failed to render TIFF");
}

static SEXP c_plotato_render_html(SEXP s_fig, SEXP s_embed) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    bool embed = Rf_asLogical(s_embed) == TRUE;
    PlotatoBuffer buf = embed
        ? plotato_render_embed_html(fig)
        : plotato_render_html(fig);
    return plotato_r_buffer_to_utf8(buf, "failed to render HTML");
}

static SEXP c_plotato_geo_projection_names(void) {
    PlotatoBuffer buf = plotato_geo_projection_names();
    return plotato_r_buffer_to_utf8(buf, "failed to query geo projection names");
}

static SEXP c_plotato_format_chem_formula(SEXP s_expr) {
    const char *expr = plotato_r_req_string(s_expr, "expr");
    PlotatoBuffer buf = plotato_format_chem_formula(expr);
    return plotato_r_buffer_to_utf8(buf, "failed to format chemical formula");
}

/* =========================================================================
 * Section A: Axes, Guides, Layout, Composition & CVD
 * ========================================================================= */

static SEXP c_plotato_set_axes_date_format(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_axis,
    SEXP s_fmt,
    SEXP s_tz_offset
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    int axis = Rf_asInteger(s_axis);
    int tz = Rf_asInteger(s_tz_offset);
    if (axis == NA_INTEGER || (axis != 0 && axis != 1)) {
        Rf_error("plotato: axis must be 0 (x) or 1 (y)");
    }
    if (tz == NA_INTEGER) {
        tz = 0;
    }
    if (plotato_set_axes_date_format(
            fig, ax, (int32_t) axis, plotato_r_opt_string(s_fmt), (int32_t) tz
        ) != 0) {
        plotato_r_stop("failed to set date format");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_series_colorbar(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_series_idx,
    SEXP s_side,
    SEXP s_label
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    int sidx = Rf_asInteger(s_series_idx);
    if (sidx == NA_INTEGER) {
        sidx = -1;
    }
    if (plotato_add_series_colorbar(
            fig, ax, (int32_t) sidx, plotato_r_opt_string(s_side), plotato_r_opt_string(s_label)
        ) != 0) {
        plotato_r_stop("failed to add series colorbar");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_card(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_x,
    SEXP s_y,
    SEXP s_w,
    SEXP s_h,
    SEXP s_title,
    SEXP s_body,
    SEXP s_accent
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (plotato_add_card(
            fig, ax, Rf_asReal(s_x), Rf_asReal(s_y), Rf_asReal(s_w), Rf_asReal(s_h),
            plotato_r_opt_string(s_title), plotato_r_opt_string(s_body), plotato_r_opt_string(s_accent)
        ) != 0) {
        plotato_r_stop("failed to add card");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_adjusted_labels(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_x,
    SEXP s_y,
    SEXP s_labels,
    SEXP s_obs_x,
    SEXP s_obs_y,
    SEXP s_pad_pt,
    SEXP s_point_pad_pt,
    SEXP s_max_iter,
    SEXP s_draw_arrows,
    SEXP s_arrow_color,
    SEXP s_arrow_width,
    SEXP s_min_arrow_len_pt,
    SEXP s_font_size,
    SEXP s_text_color,
    SEXP s_bold,
    SEXP s_clamp_to_box
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);

    SEXP rx = PROTECT(Rf_coerceVector(s_x, REALSXP));
    SEXP ry = PROTECT(Rf_coerceVector(s_y, REALSXP));
    int nprot = 2;
    R_xlen_t n = Rf_xlength(rx);
    if (Rf_xlength(ry) != n) {
        UNPROTECT(nprot);
        Rf_error("plotato: x and y must have the same length");
    }
    const char *const *labels = plotato_r_str_array(s_labels, n, false, "labels");

    const double *ox_ptr = NULL;
    const double *oy_ptr = NULL;
    size_t n_obs = 0;
    if (s_obs_x != R_NilValue || s_obs_y != R_NilValue) {
        if (s_obs_x == R_NilValue || s_obs_y == R_NilValue) {
            UNPROTECT(nprot);
            Rf_error("plotato: obstacle_x and obstacle_y must both be provided or both NULL");
        }
        SEXP rox = PROTECT(Rf_coerceVector(s_obs_x, REALSXP));
        SEXP roy = PROTECT(Rf_coerceVector(s_obs_y, REALSXP));
        nprot += 2;
        if (Rf_xlength(rox) != Rf_xlength(roy)) {
            UNPROTECT(nprot);
            Rf_error("plotato: obstacle_x and obstacle_y must have the same length");
        }
        ox_ptr = REAL(rox);
        oy_ptr = REAL(roy);
        n_obs = (size_t) Rf_xlength(rox);
    }

    int32_t rc = plotato_add_adjusted_labels(
        fig,
        ax,
        REAL(rx),
        REAL(ry),
        labels,
        (size_t) n,
        ox_ptr,
        oy_ptr,
        n_obs,
        plotato_r_opt_nan(s_pad_pt),
        plotato_r_opt_nan(s_point_pad_pt),
        plotato_r_opt_size(s_max_iter, "max_iter"),
        plotato_r_flag(s_draw_arrows),
        plotato_r_opt_string(s_arrow_color),
        plotato_r_opt_nan(s_arrow_width),
        plotato_r_opt_nan(s_min_arrow_len_pt),
        plotato_r_opt_nan(s_font_size),
        plotato_r_opt_string(s_text_color),
        plotato_r_flag(s_bold),
        plotato_r_flag(s_clamp_to_box)
    );
    UNPROTECT(nprot);
    if (rc != 0) {
        plotato_r_stop("failed to add adjusted labels");
    }
    return R_NilValue;
}

static SEXP c_plotato_compose_grid(
    SEXP s_figs,
    SEXP s_nrows,
    SEXP s_ncols,
    SEXP s_width_ratios,
    SEXP s_height_ratios,
    SEXP s_abc_style,
    SEXP s_suptitle,
    SEXP s_collect_legends
) {
    if (TYPEOF(s_figs) != VECSXP) {
        Rf_error("plotato: figs must be a list of plotato_figure or NULL spacers");
    }
    int nrows = Rf_asInteger(s_nrows);
    int ncols = Rf_asInteger(s_ncols);
    if (nrows == NA_INTEGER || nrows <= 0 || ncols == NA_INTEGER || ncols <= 0) {
        Rf_error("plotato: nrows and ncols must be positive integers");
    }
    R_xlen_t total = (R_xlen_t) nrows * (R_xlen_t) ncols;
    if (Rf_xlength(s_figs) != total) {
        Rf_error("plotato: figs length must equal nrows * ncols");
    }

    const PlotatoFigure **ptrs =
        (const PlotatoFigure **) R_alloc((size_t) total, sizeof(const PlotatoFigure *));
    for (R_xlen_t i = 0; i < total; i++) {
        SEXP elt = VECTOR_ELT(s_figs, i);
        ptrs[i] = (elt == R_NilValue) ? NULL : plotato_r_unwrap_figure(elt);
    }

    int nprot = 0;
    const double *wr_ptr = NULL;
    if (s_width_ratios != R_NilValue) {
        SEXP rwr = PROTECT(Rf_coerceVector(s_width_ratios, REALSXP));
        nprot++;
        if (Rf_xlength(rwr) != (R_xlen_t) ncols) {
            UNPROTECT(nprot);
            Rf_error("plotato: width_ratios must have length ncols");
        }
        wr_ptr = REAL(rwr);
    }
    const double *hr_ptr = NULL;
    if (s_height_ratios != R_NilValue) {
        SEXP rhr = PROTECT(Rf_coerceVector(s_height_ratios, REALSXP));
        nprot++;
        if (Rf_xlength(rhr) != (R_xlen_t) nrows) {
            UNPROTECT(nprot);
            Rf_error("plotato: height_ratios must have length nrows");
        }
        hr_ptr = REAL(rhr);
    }

    PlotatoFigure *out = plotato_compose_grid(
        ptrs,
        (size_t) nrows,
        (size_t) ncols,
        wr_ptr,
        hr_ptr,
        plotato_r_opt_string(s_abc_style),
        plotato_r_opt_string(s_suptitle),
        plotato_r_opt_string(s_collect_legends)
    );
    if (nprot > 0) {
        UNPROTECT(nprot);
    }
    return plotato_r_wrap_figure(out);
}

static SEXP c_plotato_figure_axes_at_cell(SEXP s_fig, SEXP s_row, SEXP s_col) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    int row = Rf_asInteger(s_row);
    int col = Rf_asInteger(s_col);
    if (row == NA_INTEGER || row < 0 || col == NA_INTEGER || col < 0) {
        Rf_error("plotato: row and col must be non-negative integers");
    }
    int32_t idx = plotato_figure_axes_at_cell(fig, (uint32_t) row, (uint32_t) col);
    if (idx < 0) {
        return Rf_ScalarInteger(NA_INTEGER);
    }
    return Rf_ScalarInteger((int) idx + 1);
}

static SEXP c_plotato_configure_broken_axes(
    SEXP s_fig,
    SEXP s_axes_ids,
    SEXP s_seg_lo,
    SEXP s_seg_hi,
    SEXP s_is_y,
    SEXP s_slash_size,
    SEXP s_apply_ratios
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    SEXP rlo = PROTECT(Rf_coerceVector(s_seg_lo, REALSXP));
    SEXP rhi = PROTECT(Rf_coerceVector(s_seg_hi, REALSXP));
    R_xlen_t n = Rf_xlength(rlo);
    if (Rf_xlength(rhi) != n) {
        UNPROTECT(2);
        Rf_error("plotato: seg_lo and seg_hi must have the same length");
    }
    const uint32_t *axes_ids = plotato_r_u32_array(s_axes_ids, n, "axes_ids");

    int32_t rc = plotato_configure_broken_axes(
        fig,
        axes_ids,
        REAL(rlo),
        REAL(rhi),
        (size_t) n,
        plotato_r_flag(s_is_y),
        plotato_r_opt_zero(s_slash_size),
        plotato_r_flag(s_apply_ratios)
    );
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to configure broken axes");
    }
    return R_NilValue;
}

static SEXP c_plotato_simulate_cvd_rgb(
    SEXP s_r,
    SEXP s_g,
    SEXP s_b,
    SEXP s_cvd_type,
    SEXP s_severity
) {
    int r = Rf_asInteger(s_r);
    int g = Rf_asInteger(s_g);
    int b = Rf_asInteger(s_b);
    if (r == NA_INTEGER || g == NA_INTEGER || b == NA_INTEGER ||
        r < 0 || r > 255 || g < 0 || g > 255 || b < 0 || b > 255) {
        Rf_error("plotato: RGB values must be integers in 0..255");
    }
    uint8_t out_r = 0, out_g = 0, out_b = 0;
    if (plotato_simulate_cvd_rgb(
            (uint8_t) r, (uint8_t) g, (uint8_t) b,
            (int32_t) Rf_asInteger(s_cvd_type), Rf_asReal(s_severity),
            &out_r, &out_g, &out_b
        ) != 0) {
        plotato_r_stop("failed to simulate CVD RGB");
    }
    SEXP out = PROTECT(Rf_allocVector(INTSXP, 3));
    INTEGER(out)[0] = (int) out_r;
    INTEGER(out)[1] = (int) out_g;
    INTEGER(out)[2] = (int) out_b;
    SEXP nms = PROTECT(Rf_allocVector(STRSXP, 3));
    SET_STRING_ELT(nms, 0, Rf_mkChar("r"));
    SET_STRING_ELT(nms, 1, Rf_mkChar("g"));
    SET_STRING_ELT(nms, 2, Rf_mkChar("b"));
    Rf_setAttrib(out, R_NamesSymbol, nms);
    UNPROTECT(2);
    return out;
}

/* =========================================================================
 * Section B: Statistical, Distribution, Flow & Multivariate Plots
 * ========================================================================= */

static SEXP c_plotato_add_beeswarm(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_values,
    SEXP s_lens,
    SEXP s_labels,
    SEXP s_max_width,
    SEXP s_marker_size,
    SEXP s_horizontal
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rv = PROTECT(Rf_coerceVector(s_values, REALSXP));
    R_xlen_t n_groups = 0;
    const size_t *lens = plotato_r_size_array(s_lens, &n_groups, "group_lens");
    const char *const *labels = plotato_r_str_array(s_labels, n_groups, true, "group_labels");

    int32_t rc = plotato_add_beeswarm(
        fig, ax, REAL(rv), lens, labels, (size_t) n_groups,
        plotato_r_opt_zero(s_max_width),
        plotato_r_opt_zero(s_marker_size),
        plotato_r_flag(s_horizontal)
    );
    UNPROTECT(1);
    if (rc != 0) {
        plotato_r_stop("failed to add beeswarm plot");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_grouped_boxplot(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_cat_labels,
    SEXP s_n_cats,
    SEXP s_hue_labels,
    SEXP s_n_hues,
    SEXP s_cell_values,
    SEXP s_cell_lens,
    SEXP s_group_width,
    SEXP s_horizontal
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    int n_cats = Rf_asInteger(s_n_cats);
    int n_hues = Rf_asInteger(s_n_hues);
    if (n_cats == NA_INTEGER || n_cats <= 0 || n_hues == NA_INTEGER || n_hues <= 0) {
        Rf_error("plotato: n_categories and n_hues must be positive integers");
    }
    SEXP rv = PROTECT(Rf_coerceVector(s_cell_values, REALSXP));
    R_xlen_t n_cells = 0;
    const size_t *lens = plotato_r_size_array(s_cell_lens, &n_cells, "cell_lens");
    if (n_cells != (R_xlen_t) n_cats * (R_xlen_t) n_hues) {
        UNPROTECT(1);
        Rf_error("plotato: cell_lens length must equal n_hues * n_categories");
    }
    const char *const *cats = plotato_r_str_array(s_cat_labels, n_cats, true, "category_labels");
    const char *const *hues = plotato_r_str_array(s_hue_labels, n_hues, true, "hue_labels");

    int32_t rc = plotato_add_grouped_boxplot(
        fig, ax, cats, (size_t) n_cats, hues, (size_t) n_hues,
        REAL(rv), lens, plotato_r_opt_zero(s_group_width), plotato_r_flag(s_horizontal)
    );
    UNPROTECT(1);
    if (rc != 0) {
        plotato_r_stop("failed to add grouped boxplot");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_grouped_violin(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_cat_labels,
    SEXP s_n_cats,
    SEXP s_hue_labels,
    SEXP s_n_hues,
    SEXP s_cell_values,
    SEXP s_cell_lens,
    SEXP s_group_width,
    SEXP s_horizontal
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    int n_cats = Rf_asInteger(s_n_cats);
    int n_hues = Rf_asInteger(s_n_hues);
    if (n_cats == NA_INTEGER || n_cats <= 0 || n_hues == NA_INTEGER || n_hues <= 0) {
        Rf_error("plotato: n_categories and n_hues must be positive integers");
    }
    SEXP rv = PROTECT(Rf_coerceVector(s_cell_values, REALSXP));
    R_xlen_t n_cells = 0;
    const size_t *lens = plotato_r_size_array(s_cell_lens, &n_cells, "cell_lens");
    if (n_cells != (R_xlen_t) n_cats * (R_xlen_t) n_hues) {
        UNPROTECT(1);
        Rf_error("plotato: cell_lens length must equal n_hues * n_categories");
    }
    const char *const *cats = plotato_r_str_array(s_cat_labels, n_cats, true, "category_labels");
    const char *const *hues = plotato_r_str_array(s_hue_labels, n_hues, true, "hue_labels");

    int32_t rc = plotato_add_grouped_violin(
        fig, ax, cats, (size_t) n_cats, hues, (size_t) n_hues,
        REAL(rv), lens, plotato_r_opt_zero(s_group_width), plotato_r_flag(s_horizontal)
    );
    UNPROTECT(1);
    if (rc != 0) {
        plotato_r_stop("failed to add grouped violin");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_raincloud(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_values,
    SEXP s_lens,
    SEXP s_labels,
    SEXP s_horizontal,
    SEXP s_width,
    SEXP s_show_box,
    SEXP s_show_means,
    SEXP s_show_rain
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rv = PROTECT(Rf_coerceVector(s_values, REALSXP));
    R_xlen_t n_groups = 0;
    const size_t *lens = plotato_r_size_array(s_lens, &n_groups, "group_lens");
    const char *const *labels = plotato_r_str_array(s_labels, n_groups, true, "group_labels");

    int32_t rc = plotato_add_raincloud(
        fig, ax, REAL(rv), lens, labels, (size_t) n_groups,
        plotato_r_flag(s_horizontal),
        plotato_r_opt_zero(s_width),
        plotato_r_flag(s_show_box),
        plotato_r_flag(s_show_means),
        plotato_r_flag(s_show_rain)
    );
    UNPROTECT(1);
    if (rc != 0) {
        plotato_r_stop("failed to add raincloud plot");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_ridgeline(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_values,
    SEXP s_lens,
    SEXP s_labels,
    SEXP s_overlap,
    SEXP s_bandwidth,
    SEXP s_show_medians,
    SEXP s_cmap
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rv = PROTECT(Rf_coerceVector(s_values, REALSXP));
    R_xlen_t n_groups = 0;
    const size_t *lens = plotato_r_size_array(s_lens, &n_groups, "group_lens");
    const char *const *labels = plotato_r_str_array(s_labels, n_groups, true, "group_labels");

    int32_t rc = plotato_add_ridgeline(
        fig, ax, REAL(rv), lens, labels, (size_t) n_groups,
        plotato_r_opt_zero(s_overlap),
        plotato_r_opt_zero(s_bandwidth),
        plotato_r_flag(s_show_medians),
        plotato_r_opt_string(s_cmap)
    );
    UNPROTECT(1);
    if (rc != 0) {
        plotato_r_stop("failed to add ridgeline plot");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_treemap(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_labels,
    SEXP s_values,
    SEXP s_pad,
    SEXP s_show_values
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rv = PROTECT(Rf_coerceVector(s_values, REALSXP));
    R_xlen_t n = Rf_xlength(rv);
    const char *const *labels = plotato_r_str_array(s_labels, n, true, "labels");
    double pad = (s_pad == R_NilValue) ? -1.0 : Rf_asReal(s_pad);
    if (ISNA(pad) || ISNAN(pad)) pad = -1.0;

    int32_t rc = plotato_add_treemap(
        fig, ax, labels, REAL(rv), (size_t) n, pad, plotato_r_flag(s_show_values)
    );
    UNPROTECT(1);
    if (rc != 0) {
        plotato_r_stop("failed to add treemap");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_sankey(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_sources,
    SEXP s_targets,
    SEXP s_values,
    SEXP s_node_width,
    SEXP s_node_pad,
    SEXP s_flow_alpha,
    SEXP s_show_values
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rv = PROTECT(Rf_coerceVector(s_values, REALSXP));
    R_xlen_t n = Rf_xlength(rv);
    const char *const *sources = plotato_r_str_array(s_sources, n, false, "sources");
    const char *const *targets = plotato_r_str_array(s_targets, n, false, "targets");
    double node_pad = (s_node_pad == R_NilValue) ? -1.0 : Rf_asReal(s_node_pad);
    if (ISNA(node_pad) || ISNAN(node_pad)) node_pad = -1.0;

    int32_t rc = plotato_add_sankey(
        fig, ax, sources, targets, REAL(rv), (size_t) n,
        plotato_r_opt_zero(s_node_width),
        node_pad,
        plotato_r_opt_zero(s_flow_alpha),
        plotato_r_flag(s_show_values)
    );
    UNPROTECT(1);
    if (rc != 0) {
        plotato_r_stop("failed to add sankey diagram");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_curved_quiver(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_x,
    SEXP s_y,
    SEXP s_u,
    SEXP s_v,
    SEXP s_density,
    SEXP s_cmap
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rx = PROTECT(Rf_coerceVector(s_x, REALSXP));
    SEXP ry = PROTECT(Rf_coerceVector(s_y, REALSXP));
    SEXP ru = PROTECT(Rf_coerceVector(s_u, REALSXP));
    SEXP rv = PROTECT(Rf_coerceVector(s_v, REALSXP));
    R_xlen_t nx = Rf_xlength(rx);
    R_xlen_t ny = Rf_xlength(ry);
    R_xlen_t expected = nx * ny;
    if (Rf_xlength(ru) != expected || Rf_xlength(rv) != expected) {
        UNPROTECT(4);
        Rf_error("plotato: u and v must have length length(x) * length(y)");
    }

    int32_t rc = plotato_add_curved_quiver(
        fig, ax, REAL(rx), (size_t) nx, REAL(ry), (size_t) ny,
        REAL(ru), REAL(rv), plotato_r_opt_zero(s_density), plotato_r_opt_string(s_cmap)
    );
    UNPROTECT(4);
    if (rc != 0) {
        plotato_r_stop("failed to add curved quiver");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_qqplot(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_samples,
    SEXP s_show_ci,
    SEXP s_ci_level
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rs = PROTECT(Rf_coerceVector(s_samples, REALSXP));

    int32_t rc = plotato_add_qqplot(
        fig, ax, REAL(rs), (size_t) Rf_xlength(rs),
        plotato_r_flag(s_show_ci), plotato_r_opt_zero(s_ci_level)
    );
    UNPROTECT(1);
    if (rc != 0) {
        plotato_r_stop("failed to add Q-Q plot");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_bland_altman(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_m1,
    SEXP s_m2,
    SEXP s_loa_sd,
    SEXP s_show_band
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rm1 = PROTECT(Rf_coerceVector(s_m1, REALSXP));
    SEXP rm2 = PROTECT(Rf_coerceVector(s_m2, REALSXP));
    R_xlen_t n = Rf_xlength(rm1);
    if (Rf_xlength(rm2) != n) {
        UNPROTECT(2);
        Rf_error("plotato: m1 and m2 must have the same length");
    }

    int32_t rc = plotato_add_bland_altman(
        fig, ax, REAL(rm1), REAL(rm2), (size_t) n,
        plotato_r_opt_zero(s_loa_sd), plotato_r_flag(s_show_band)
    );
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to add Bland-Altman plot");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_chord(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_matrix,
    SEXP s_n,
    SEXP s_labels,
    SEXP s_gap_deg,
    SEXP s_alpha
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    int n = Rf_asInteger(s_n);
    if (n == NA_INTEGER || n <= 0) {
        Rf_error("plotato: chord matrix dimension n must be positive");
    }
    SEXP rm = PROTECT(Rf_coerceVector(s_matrix, REALSXP));
    if ((size_t) Rf_xlength(rm) != (size_t) n * (size_t) n) {
        UNPROTECT(1);
        Rf_error("plotato: chord matrix length must equal n * n");
    }
    const char *const *labels = plotato_r_str_array(s_labels, n, true, "labels");
    double gap = (s_gap_deg == R_NilValue) ? -1.0 : Rf_asReal(s_gap_deg);
    if (ISNA(gap) || ISNAN(gap)) gap = -1.0;

    int32_t rc = plotato_add_chord(
        fig, ax, REAL(rm), (size_t) n, labels, gap, plotato_r_opt_zero(s_alpha)
    );
    UNPROTECT(1);
    if (rc != 0) {
        plotato_r_stop("failed to add chord diagram");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_parallel_coords(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_columns,
    SEXP s_rows_flat,
    SEXP s_n_rows,
    SEXP s_group_ids,
    SEXP s_group_labels,
    SEXP s_normalize,
    SEXP s_curved
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (TYPEOF(s_columns) != STRSXP) {
        Rf_error("plotato: columns must be a character vector");
    }
    R_xlen_t n_cols = Rf_xlength(s_columns);
    int n_rows = Rf_asInteger(s_n_rows);
    if (n_rows == NA_INTEGER || n_rows <= 0) {
        Rf_error("plotato: n_rows must be a positive integer");
    }
    SEXP rflat = PROTECT(Rf_coerceVector(s_rows_flat, REALSXP));
    if ((size_t) Rf_xlength(rflat) != (size_t) n_rows * (size_t) n_cols) {
        UNPROTECT(1);
        Rf_error("plotato: rows_flat length must equal n_rows * n_cols");
    }
    const char *const *cols = plotato_r_str_array(s_columns, n_cols, false, "columns");
    const size_t *gids = NULL;
    if (s_group_ids != R_NilValue) {
        R_xlen_t glen = 0;
        gids = plotato_r_size_array(s_group_ids, &glen, "group_ids");
        if (glen != (R_xlen_t) n_rows) {
            UNPROTECT(1);
            Rf_error("plotato: group_ids length must match n_rows");
        }
    }
    R_xlen_t n_groups = (s_group_labels == R_NilValue) ? 0 : Rf_xlength(s_group_labels);
    const char *const *glabels = plotato_r_str_array(s_group_labels, n_groups, true, "group_labels");

    int32_t rc = plotato_add_parallel_coords(
        fig, ax, cols, (size_t) n_cols, REAL(rflat), (size_t) n_rows,
        gids, glabels, (size_t) n_groups,
        plotato_r_flag(s_normalize), plotato_r_flag(s_curved)
    );
    UNPROTECT(1);
    if (rc != 0) {
        plotato_r_stop("failed to add parallel coordinates plot");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_radar(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_axes_labels,
    SEXP s_n_axes,
    SEXP s_series_labels,
    SEXP s_series_flat,
    SEXP s_n_series,
    SEXP s_n_rings,
    SEXP s_circular,
    SEXP s_fill_alpha
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    int n_axes = Rf_asInteger(s_n_axes);
    int n_series = Rf_asInteger(s_n_series);
    if (n_axes == NA_INTEGER || n_axes < 3 || n_series == NA_INTEGER || n_series <= 0) {
        Rf_error("plotato: radar requires n_axes >= 3 and n_series >= 1");
    }
    SEXP rflat = PROTECT(Rf_coerceVector(s_series_flat, REALSXP));
    if ((size_t) Rf_xlength(rflat) != (size_t) n_series * (size_t) n_axes) {
        UNPROTECT(1);
        Rf_error("plotato: series_flat length must equal n_series * n_axes");
    }
    const char *const *alabels = plotato_r_str_array(s_axes_labels, n_axes, true, "axes_labels");
    const char *const *slabels = plotato_r_str_array(s_series_labels, n_series, true, "series_labels");
    int n_rings = Rf_asInteger(s_n_rings);
    if (n_rings == NA_INTEGER || n_rings < 0) n_rings = 0;
    double fill_alpha = (s_fill_alpha == R_NilValue) ? -1.0 : Rf_asReal(s_fill_alpha);
    if (ISNA(fill_alpha) || ISNAN(fill_alpha)) fill_alpha = -1.0;

    int32_t rc = plotato_add_radar(
        fig, ax, alabels, (size_t) n_axes, slabels, REAL(rflat), (size_t) n_series,
        (uint32_t) n_rings, plotato_r_flag(s_circular), fill_alpha
    );
    UNPROTECT(1);
    if (rc != 0) {
        plotato_r_stop("failed to add radar chart");
    }
    return R_NilValue;
}

static SEXP c_plotato_welch_ttest_pvalue(SEXP s_a, SEXP s_b) {
    SEXP ra = PROTECT(Rf_coerceVector(s_a, REALSXP));
    SEXP rb = PROTECT(Rf_coerceVector(s_b, REALSXP));
    double p = plotato_welch_ttest_pvalue(
        REAL(ra), (size_t) Rf_xlength(ra), REAL(rb), (size_t) Rf_xlength(rb)
    );
    UNPROTECT(2);
    return Rf_ScalarReal(p);
}

static SEXP c_plotato_mann_whitney_u_pvalue(SEXP s_a, SEXP s_b) {
    SEXP ra = PROTECT(Rf_coerceVector(s_a, REALSXP));
    SEXP rb = PROTECT(Rf_coerceVector(s_b, REALSXP));
    double p = plotato_mann_whitney_u_pvalue(
        REAL(ra), (size_t) Rf_xlength(ra), REAL(rb), (size_t) Rf_xlength(rb)
    );
    UNPROTECT(2);
    return Rf_ScalarReal(p);
}

static SEXP c_plotato_add_stat_bracket(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_x1,
    SEXP s_x2,
    SEXP s_y,
    SEXP s_label,
    SEXP s_pvalue
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (plotato_add_stat_bracket(
            fig, ax, Rf_asReal(s_x1), Rf_asReal(s_x2),
            plotato_r_opt_nan(s_y),
            plotato_r_opt_string(s_label),
            plotato_r_opt_nan(s_pvalue)
        ) != 0) {
        plotato_r_stop("failed to add stat bracket");
    }
    return R_NilValue;
}

static SEXP c_plotato_hierarchical_cluster_order(
    SEXP s_data,
    SEXP s_n_rows,
    SEXP s_n_cols,
    SEXP s_metric,
    SEXP s_method
) {
    int n_rows = Rf_asInteger(s_n_rows);
    int n_cols = Rf_asInteger(s_n_cols);
    if (n_rows == NA_INTEGER || n_rows <= 0 || n_cols == NA_INTEGER || n_cols <= 0) {
        Rf_error("plotato: n_rows and n_cols must be positive integers");
    }
    SEXP rd = PROTECT(Rf_coerceVector(s_data, REALSXP));
    if ((size_t) Rf_xlength(rd) != (size_t) n_rows * (size_t) n_cols) {
        UNPROTECT(1);
        Rf_error("plotato: data length must equal n_rows * n_cols");
    }
    size_t *order_buf = (size_t *) R_alloc((size_t) n_rows, sizeof(size_t));
    int32_t rc = plotato_hierarchical_cluster_order(
        REAL(rd), (size_t) n_rows, (size_t) n_cols,
        plotato_r_opt_string(s_metric), plotato_r_opt_string(s_method), order_buf
    );
    UNPROTECT(1);
    if (rc != 0) {
        plotato_r_stop("failed to compute hierarchical cluster order");
    }
    SEXP out = PROTECT(Rf_allocVector(INTSXP, n_rows));
    for (int i = 0; i < n_rows; i++) {
        INTEGER(out)[i] = (int) order_buf[i] + 1;
    }
    UNPROTECT(1);
    return out;
}

static SEXP c_plotato_add_dendrogram(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_data,
    SEXP s_n_rows,
    SEXP s_n_cols,
    SEXP s_metric,
    SEXP s_method,
    SEXP s_orientation,
    SEXP s_color,
    SEXP s_linewidth
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    int n_rows = Rf_asInteger(s_n_rows);
    int n_cols = Rf_asInteger(s_n_cols);
    if (n_rows == NA_INTEGER || n_rows <= 0 || n_cols == NA_INTEGER || n_cols <= 0) {
        Rf_error("plotato: n_rows and n_cols must be positive integers");
    }
    SEXP rd = PROTECT(Rf_coerceVector(s_data, REALSXP));
    if ((size_t) Rf_xlength(rd) != (size_t) n_rows * (size_t) n_cols) {
        UNPROTECT(1);
        Rf_error("plotato: data length must equal n_rows * n_cols");
    }
    size_t *order_buf = (size_t *) R_alloc((size_t) n_rows, sizeof(size_t));
    int32_t rc = plotato_add_dendrogram(
        fig, ax, REAL(rd), (size_t) n_rows, (size_t) n_cols,
        plotato_r_opt_string(s_metric), plotato_r_opt_string(s_method),
        plotato_r_opt_string(s_orientation), plotato_r_opt_string(s_color),
        plotato_r_opt_zero(s_linewidth), order_buf
    );
    UNPROTECT(1);
    if (rc != 0) {
        plotato_r_stop("failed to add dendrogram");
    }
    SEXP out = PROTECT(Rf_allocVector(INTSXP, n_rows));
    for (int i = 0; i < n_rows; i++) {
        INTEGER(out)[i] = (int) order_buf[i] + 1;
    }
    UNPROTECT(1);
    return out;
}

/* =========================================================================
 * Section C: Datashader & Dynamical Systems
 * ========================================================================= */

static SEXP c_plotato_add_datashade_points(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_x,
    SEXP s_y,
    SEXP s_values,
    SEXP s_nx,
    SEXP s_ny,
    SEXP s_agg,
    SEXP s_how,
    SEXP s_cmap,
    SEXP s_spread_px,
    SEXP s_dynspread,
    SEXP s_alpha
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rx = PROTECT(Rf_coerceVector(s_x, REALSXP));
    SEXP ry = PROTECT(Rf_coerceVector(s_y, REALSXP));
    int nprot = 2;
    R_xlen_t n = Rf_xlength(rx);
    if (Rf_xlength(ry) != n) {
        UNPROTECT(nprot);
        Rf_error("plotato: x and y must have the same length");
    }
    const double *val_ptr = NULL;
    if (s_values != R_NilValue) {
        SEXP rv = PROTECT(Rf_coerceVector(s_values, REALSXP));
        nprot++;
        if (Rf_xlength(rv) != n) {
            UNPROTECT(nprot);
            Rf_error("plotato: values must have the same length as x and y");
        }
        val_ptr = REAL(rv);
    }

    int32_t rc = plotato_add_datashade_points(
        fig, (size_t) ax, REAL(rx), REAL(ry), val_ptr, (size_t) n,
        plotato_r_opt_size(s_nx, "nx"),
        plotato_r_opt_size(s_ny, "ny"),
        plotato_r_opt_string(s_agg),
        plotato_r_opt_string(s_how),
        plotato_r_opt_string(s_cmap),
        plotato_r_opt_size(s_spread_px, "spread_px"),
        Rf_asLogical(s_dynspread) == TRUE,
        plotato_r_opt_zero(s_alpha)
    );
    UNPROTECT(nprot);
    if (rc != 0) {
        plotato_r_stop("failed to add datashade points");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_datashade_lines(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_x,
    SEXP s_y,
    SEXP s_values,
    SEXP s_nx,
    SEXP s_ny,
    SEXP s_agg,
    SEXP s_how,
    SEXP s_cmap,
    SEXP s_spread_px,
    SEXP s_dynspread,
    SEXP s_alpha
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rx = PROTECT(Rf_coerceVector(s_x, REALSXP));
    SEXP ry = PROTECT(Rf_coerceVector(s_y, REALSXP));
    int nprot = 2;
    R_xlen_t n = Rf_xlength(rx);
    if (Rf_xlength(ry) != n) {
        UNPROTECT(nprot);
        Rf_error("plotato: x and y must have the same length");
    }
    const double *val_ptr = NULL;
    if (s_values != R_NilValue) {
        SEXP rv = PROTECT(Rf_coerceVector(s_values, REALSXP));
        nprot++;
        if (Rf_xlength(rv) != n) {
            UNPROTECT(nprot);
            Rf_error("plotato: values must have the same length as x and y");
        }
        val_ptr = REAL(rv);
    }

    int32_t rc = plotato_add_datashade_lines(
        fig, (size_t) ax, REAL(rx), REAL(ry), val_ptr, (size_t) n,
        plotato_r_opt_size(s_nx, "nx"),
        plotato_r_opt_size(s_ny, "ny"),
        plotato_r_opt_string(s_agg),
        plotato_r_opt_string(s_how),
        plotato_r_opt_string(s_cmap),
        plotato_r_opt_size(s_spread_px, "spread_px"),
        Rf_asLogical(s_dynspread) == TRUE,
        plotato_r_opt_zero(s_alpha)
    );
    UNPROTECT(nprot);
    if (rc != 0) {
        plotato_r_stop("failed to add datashade lines");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_datashade_categorical(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_x,
    SEXP s_y,
    SEXP s_categories,
    SEXP s_colors,
    SEXP s_nx,
    SEXP s_ny,
    SEXP s_how,
    SEXP s_spread_px,
    SEXP s_dynspread,
    SEXP s_alpha
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rx = PROTECT(Rf_coerceVector(s_x, REALSXP));
    SEXP ry = PROTECT(Rf_coerceVector(s_y, REALSXP));
    R_xlen_t n = Rf_xlength(rx);
    if (Rf_xlength(ry) != n) {
        UNPROTECT(2);
        Rf_error("plotato: x and y must have the same length");
    }
    const uint32_t *cats = plotato_r_u32_array(s_categories, n, "categories");
    if (TYPEOF(s_colors) != STRSXP) {
        UNPROTECT(2);
        Rf_error("plotato: colors must be a character vector");
    }
    R_xlen_t n_colors = Rf_xlength(s_colors);
    const char *const *colors = plotato_r_str_array(s_colors, n_colors, false, "colors");

    int32_t rc = plotato_add_datashade_categorical(
        fig, (size_t) ax, REAL(rx), REAL(ry), cats, (size_t) n,
        colors, (size_t) n_colors,
        plotato_r_opt_size(s_nx, "nx"),
        plotato_r_opt_size(s_ny, "ny"),
        plotato_r_opt_string(s_how),
        plotato_r_opt_size(s_spread_px, "spread_px"),
        Rf_asLogical(s_dynspread) == TRUE,
        plotato_r_opt_zero(s_alpha)
    );
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to add categorical datashade");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_fixed_points(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_x,
    SEXP s_y,
    SEXP s_stability,
    SEXP s_labels,
    SEXP s_color,
    SEXP s_marker_size
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rx = PROTECT(Rf_coerceVector(s_x, REALSXP));
    SEXP ry = PROTECT(Rf_coerceVector(s_y, REALSXP));
    R_xlen_t n = Rf_xlength(rx);
    if (Rf_xlength(ry) != n) {
        UNPROTECT(2);
        Rf_error("plotato: x and y must have the same length");
    }
    const int32_t *stab = plotato_r_i32_array(s_stability, n, "stability_codes");
    const char *const *labels = plotato_r_str_array(s_labels, n, true, "labels");

    int32_t rc = plotato_add_fixed_points(
        fig, ax, REAL(rx), REAL(ry), stab, labels, (size_t) n,
        plotato_r_opt_string(s_color), plotato_r_opt_zero(s_marker_size)
    );
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to add fixed points");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_bifurcation(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_x,
    SEXP s_y,
    SEXP s_stable_flags,
    SEXP s_color,
    SEXP s_linewidth,
    SEXP s_mark_bifurcations
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rx = PROTECT(Rf_coerceVector(s_x, REALSXP));
    SEXP ry = PROTECT(Rf_coerceVector(s_y, REALSXP));
    R_xlen_t n = Rf_xlength(rx);
    if (Rf_xlength(ry) != n) {
        UNPROTECT(2);
        Rf_error("plotato: x and y must have the same length");
    }
    const int32_t *flags = plotato_r_i32_array(s_stable_flags, n, "stable_flags");

    int32_t rc = plotato_add_bifurcation(
        fig, ax, REAL(rx), REAL(ry), flags, (size_t) n,
        plotato_r_opt_string(s_color), plotato_r_opt_zero(s_linewidth),
        plotato_r_flag(s_mark_bifurcations)
    );
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to add bifurcation branch");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_trajectory(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_x,
    SEXP s_y,
    SEXP s_color,
    SEXP s_linewidth,
    SEXP s_n_arrows,
    SEXP s_label
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rx = PROTECT(Rf_coerceVector(s_x, REALSXP));
    SEXP ry = PROTECT(Rf_coerceVector(s_y, REALSXP));
    R_xlen_t n = Rf_xlength(rx);
    if (Rf_xlength(ry) != n) {
        UNPROTECT(2);
        Rf_error("plotato: x and y must have the same length");
    }

    int32_t rc = plotato_add_trajectory(
        fig, ax, REAL(rx), REAL(ry), (size_t) n,
        plotato_r_opt_string(s_color), plotato_r_opt_zero(s_linewidth),
        plotato_r_opt_size(s_n_arrows, "n_arrows"), plotato_r_opt_string(s_label)
    );
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to add phase trajectory");
    }
    return R_NilValue;
}

/* =========================================================================
 * Section D: Geo & Cartography
 * ========================================================================= */

static SEXP c_plotato_set_axes_geo(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_projection,
    SEXP s_center_lon,
    SEXP s_center_lat
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    const char *proj = plotato_r_req_string(s_projection, "projection");
    if (plotato_set_axes_geo(
            fig, ax, proj, plotato_r_opt_nan(s_center_lon), plotato_r_opt_nan(s_center_lat)
        ) != 0) {
        plotato_r_stop("failed to set geographic projection");
    }
    return R_NilValue;
}

static SEXP c_plotato_set_basemap(SEXP s_fig, SEXP s_ax, SEXP s_preset) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    const char *preset = plotato_r_req_string(s_preset, "preset");
    if (plotato_set_basemap(fig, ax, preset) != 0) {
        plotato_r_stop("failed to set basemap preset");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_country_choropleth(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_codes,
    SEXP s_values,
    SEXP s_colormap,
    SEXP s_vmin,
    SEXP s_vmax,
    SEXP s_missing_color
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rv = PROTECT(Rf_coerceVector(s_values, REALSXP));
    R_xlen_t n = Rf_xlength(rv);
    const char *const *codes = plotato_r_str_array(s_codes, n, false, "codes");

    int32_t rc = plotato_add_country_choropleth(
        fig, ax, codes, REAL(rv), (size_t) n,
        plotato_r_opt_string(s_colormap),
        plotato_r_opt_nan(s_vmin),
        plotato_r_opt_nan(s_vmax),
        plotato_r_opt_string(s_missing_color)
    );
    UNPROTECT(1);
    if (rc != 0) {
        plotato_r_stop("failed to add country choropleth");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_geojson_choropleth(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_geojson,
    SEXP s_value_property,
    SEXP s_colormap,
    SEXP s_vmin,
    SEXP s_vmax,
    SEXP s_missing_color
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    const char *geojson = plotato_r_req_string(s_geojson, "geojson");
    const char *prop = plotato_r_req_string(s_value_property, "value_property");

    if (plotato_add_geojson_choropleth(
            fig, ax, geojson, prop,
            plotato_r_opt_string(s_colormap),
            plotato_r_opt_nan(s_vmin),
            plotato_r_opt_nan(s_vmax),
            plotato_r_opt_string(s_missing_color)
        ) != 0) {
        plotato_r_stop("failed to add GeoJSON choropleth");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_great_circle(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_lon0,
    SEXP s_lat0,
    SEXP s_lon1,
    SEXP s_lat1,
    SEXP s_color,
    SEXP s_linewidth,
    SEXP s_n_arrows,
    SEXP s_label
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (plotato_add_great_circle(
            fig, ax,
            Rf_asReal(s_lon0), Rf_asReal(s_lat0), Rf_asReal(s_lon1), Rf_asReal(s_lat1),
            plotato_r_opt_string(s_color), plotato_r_opt_zero(s_linewidth),
            plotato_r_opt_size(s_n_arrows, "n_arrows"), plotato_r_opt_string(s_label)
        ) != 0) {
        plotato_r_stop("failed to add great circle");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_tissot(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_lons,
    SEXP s_lats,
    SEXP s_radius_km,
    SEXP s_color,
    SEXP s_alpha
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rlon = PROTECT(Rf_coerceVector(s_lons, REALSXP));
    SEXP rlat = PROTECT(Rf_coerceVector(s_lats, REALSXP));
    R_xlen_t n = Rf_xlength(rlon);
    if (Rf_xlength(rlat) != n) {
        UNPROTECT(2);
        Rf_error("plotato: lons and lats must have the same length");
    }

    int32_t rc = plotato_add_tissot(
        fig, ax, REAL(rlon), REAL(rlat), (size_t) n,
        Rf_asReal(s_radius_km), plotato_r_opt_string(s_color), plotato_r_opt_nan(s_alpha)
    );
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to add Tissot indicatrices");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_north_arrow(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_x_frac,
    SEXP s_y_frac,
    SEXP s_size_frac,
    SEXP s_label
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (plotato_add_north_arrow(
            fig, ax, Rf_asReal(s_x_frac), Rf_asReal(s_y_frac),
            plotato_r_opt_zero(s_size_frac), plotato_r_opt_string(s_label)
        ) != 0) {
        plotato_r_stop("failed to add North arrow");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_geo_scalebar(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_x_frac,
    SEXP s_y_frac,
    SEXP s_length_km,
    SEXP s_units
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (plotato_add_geo_scalebar(
            fig, ax, Rf_asReal(s_x_frac), Rf_asReal(s_y_frac),
            plotato_r_opt_zero(s_length_km), plotato_r_opt_string(s_units)
        ) != 0) {
        plotato_r_stop("failed to add geographic scalebar");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_geo_raster(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_values,
    SEXP s_nrows,
    SEXP s_ncols,
    SEXP s_lon_min,
    SEXP s_lon_max,
    SEXP s_lat_min,
    SEXP s_lat_max,
    SEXP s_colormap,
    SEXP s_vmin,
    SEXP s_vmax,
    SEXP s_interp,
    SEXP s_nodata,
    SEXP s_out_rows,
    SEXP s_out_cols,
    SEXP s_alpha
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    int nrows = Rf_asInteger(s_nrows);
    int ncols = Rf_asInteger(s_ncols);
    if (nrows == NA_INTEGER || nrows <= 0 || ncols == NA_INTEGER || ncols <= 0) {
        Rf_error("plotato: geo_raster nrows and ncols must be positive integers");
    }
    SEXP rv = PROTECT(Rf_coerceVector(s_values, REALSXP));
    if ((size_t) Rf_xlength(rv) != (size_t) nrows * (size_t) ncols) {
        UNPROTECT(1);
        Rf_error("plotato: geo_raster values length must equal nrows * ncols");
    }

    int32_t rc = plotato_add_geo_raster(
        fig, ax, REAL(rv), (size_t) nrows, (size_t) ncols,
        Rf_asReal(s_lon_min), Rf_asReal(s_lon_max), Rf_asReal(s_lat_min), Rf_asReal(s_lat_max),
        plotato_r_opt_string(s_colormap),
        plotato_r_opt_nan(s_vmin), plotato_r_opt_nan(s_vmax),
        plotato_r_opt_string(s_interp), plotato_r_opt_nan(s_nodata),
        plotato_r_opt_size(s_out_rows, "out_rows"),
        plotato_r_opt_size(s_out_cols, "out_cols"),
        Rf_asReal(s_alpha)
    );
    UNPROTECT(1);
    if (rc != 0) {
        plotato_r_stop("failed to add geo raster");
    }
    return R_NilValue;
}

/* =========================================================================
 * Section E: Scientific Projections & Coordinate Systems
 * ========================================================================= */

static SEXP c_plotato_set_ternary(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_scale,
    SEXP s_nticks,
    SEXP s_tlabel,
    SEXP s_llabel,
    SEXP s_rlabel
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    int nticks = Rf_asInteger(s_nticks);
    if (nticks == NA_INTEGER || nticks < 0) nticks = 0;
    if (plotato_set_ternary(
            fig, ax, plotato_r_opt_zero(s_scale), (uint32_t) nticks,
            plotato_r_opt_string(s_tlabel), plotato_r_opt_string(s_llabel),
            plotato_r_opt_string(s_rlabel)
        ) != 0) {
        plotato_r_stop("failed to set ternary axes");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_ternary_scatter(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_t,
    SEXP s_l,
    SEXP s_r,
    SEXP s_color,
    SEXP s_size
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rt = PROTECT(Rf_coerceVector(s_t, REALSXP));
    SEXP rl = PROTECT(Rf_coerceVector(s_l, REALSXP));
    SEXP rr = PROTECT(Rf_coerceVector(s_r, REALSXP));
    R_xlen_t n = Rf_xlength(rt);
    if (Rf_xlength(rl) != n || Rf_xlength(rr) != n) {
        UNPROTECT(3);
        Rf_error("plotato: t, l, and r must have the same length");
    }

    int32_t rc = plotato_add_ternary_scatter(
        fig, ax, REAL(rt), REAL(rl), REAL(rr), (size_t) n,
        plotato_r_opt_string(s_color), plotato_r_opt_zero(s_size)
    );
    UNPROTECT(3);
    if (rc != 0) {
        plotato_r_stop("failed to add ternary scatter");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_stereonet_grid(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_kind,
    SEXP s_grid_spacing_deg,
    SEXP s_show_cardinals
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (plotato_add_stereonet_grid(
            fig, ax, plotato_r_opt_string(s_kind),
            plotato_r_opt_nan(s_grid_spacing_deg),
            plotato_r_flag(s_show_cardinals)
        ) != 0) {
        plotato_r_stop("failed to add stereonet grid");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_stereonet_planes(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_strikes,
    SEXP s_dips,
    SEXP s_kind,
    SEXP s_color,
    SEXP s_linewidth
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rs = PROTECT(Rf_coerceVector(s_strikes, REALSXP));
    SEXP rd = PROTECT(Rf_coerceVector(s_dips, REALSXP));
    R_xlen_t n = Rf_xlength(rs);
    if (Rf_xlength(rd) != n) {
        UNPROTECT(2);
        Rf_error("plotato: strikes and dips must have the same length");
    }

    int32_t rc = plotato_add_stereonet_planes(
        fig, ax, REAL(rs), REAL(rd), (size_t) n,
        plotato_r_opt_string(s_kind), plotato_r_opt_string(s_color),
        plotato_r_opt_zero(s_linewidth)
    );
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to add stereonet planes");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_stereonet_poles(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_trends,
    SEXP s_plunges,
    SEXP s_kind,
    SEXP s_color,
    SEXP s_marker_size
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rt = PROTECT(Rf_coerceVector(s_trends, REALSXP));
    SEXP rp = PROTECT(Rf_coerceVector(s_plunges, REALSXP));
    R_xlen_t n = Rf_xlength(rt);
    if (Rf_xlength(rp) != n) {
        UNPROTECT(2);
        Rf_error("plotato: trends and plunges must have the same length");
    }

    int32_t rc = plotato_add_stereonet_poles(
        fig, ax, REAL(rt), REAL(rp), (size_t) n,
        plotato_r_opt_string(s_kind), plotato_r_opt_string(s_color),
        plotato_r_opt_zero(s_marker_size)
    );
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to add stereonet poles");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_stereonet_small_circle(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_trend,
    SEXP s_plunge,
    SEXP s_half_angle,
    SEXP s_kind,
    SEXP s_color,
    SEXP s_linewidth
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (plotato_add_stereonet_small_circle(
            fig, ax, Rf_asReal(s_trend), Rf_asReal(s_plunge), Rf_asReal(s_half_angle),
            plotato_r_opt_string(s_kind), plotato_r_opt_string(s_color),
            plotato_r_opt_zero(s_linewidth)
        ) != 0) {
        plotato_r_stop("failed to add stereonet small circle");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_ipf_triangle(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_dirs_xyz,
    SEXP s_n,
    SEXP s_kind,
    SEXP s_show_grid,
    SEXP s_color_by_ipf,
    SEXP s_color,
    SEXP s_marker_size,
    SEXP s_labels
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    int n = Rf_asInteger(s_n);
    if (n == NA_INTEGER || n < 0) {
        Rf_error("plotato: n must be a non-negative integer");
    }
    SEXP rd = PROTECT(Rf_coerceVector(s_dirs_xyz, REALSXP));
    if ((size_t) Rf_xlength(rd) != (size_t) n * 3) {
        UNPROTECT(1);
        Rf_error("plotato: dirs_xyz must have length 3 * n");
    }
    const char *const *labels = plotato_r_str_array(s_labels, n, true, "labels");

    int32_t rc = plotato_add_ipf_triangle(
        fig, ax, REAL(rd), (size_t) n, plotato_r_opt_string(s_kind),
        plotato_r_flag(s_show_grid), plotato_r_flag(s_color_by_ipf),
        plotato_r_opt_string(s_color), plotato_r_opt_zero(s_marker_size), labels
    );
    UNPROTECT(1);
    if (rc != 0) {
        plotato_r_stop("failed to add IPF triangle");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_smith_grid(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_show_admittance,
    SEXP s_show_vswr
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (plotato_add_smith_grid(
            fig, ax, plotato_r_flag(s_show_admittance), plotato_r_flag(s_show_vswr)
        ) != 0) {
        plotato_r_stop("failed to add Smith chart grid");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_smith_impedance(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_z_real,
    SEXP s_z_imag,
    SEXP s_z0,
    SEXP s_color,
    SEXP s_linewidth,
    SEXP s_label
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rr = PROTECT(Rf_coerceVector(s_z_real, REALSXP));
    SEXP ri = PROTECT(Rf_coerceVector(s_z_imag, REALSXP));
    R_xlen_t n = Rf_xlength(rr);
    if (Rf_xlength(ri) != n) {
        UNPROTECT(2);
        Rf_error("plotato: z_real and z_imag must have the same length");
    }

    int32_t rc = plotato_add_smith_impedance(
        fig, ax, REAL(rr), REAL(ri), (size_t) n, Rf_asReal(s_z0),
        plotato_r_opt_string(s_color), plotato_r_opt_zero(s_linewidth),
        plotato_r_opt_string(s_label)
    );
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to add Smith impedance");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_skewt_grid(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_p_top,
    SEXP s_p_bottom,
    SEXP s_tmin,
    SEXP s_tmax
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (plotato_add_skewt_grid(
            fig, ax,
            plotato_r_opt_nan(s_p_top), plotato_r_opt_nan(s_p_bottom),
            plotato_r_opt_nan(s_tmin), plotato_r_opt_nan(s_tmax)
        ) != 0) {
        plotato_r_stop("failed to add Skew-T grid");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_skewt_sounding(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_pressure,
    SEXP s_temp,
    SEXP s_dewpoint,
    SEXP s_show_parcel,
    SEXP s_shade_cape_cin
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rp = PROTECT(Rf_coerceVector(s_pressure, REALSXP));
    SEXP rt = PROTECT(Rf_coerceVector(s_temp, REALSXP));
    int nprot = 2;
    R_xlen_t n = Rf_xlength(rp);
    if (Rf_xlength(rt) != n) {
        UNPROTECT(nprot);
        Rf_error("plotato: pressure and temp must have the same length");
    }
    const double *td_ptr = NULL;
    if (s_dewpoint != R_NilValue) {
        SEXP rtd = PROTECT(Rf_coerceVector(s_dewpoint, REALSXP));
        nprot++;
        if (Rf_xlength(rtd) != n) {
            UNPROTECT(nprot);
            Rf_error("plotato: dewpoint must have the same length as pressure");
        }
        td_ptr = REAL(rtd);
    }

    int32_t rc = plotato_add_skewt_sounding(
        fig, ax, REAL(rp), REAL(rt), td_ptr, (size_t) n,
        plotato_r_flag(s_show_parcel), plotato_r_flag(s_shade_cape_cin)
    );
    UNPROTECT(nprot);
    if (rc != 0) {
        plotato_r_stop("failed to add Skew-T sounding");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_poincare_grid(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_show_rings,
    SEXP s_tiling_p,
    SEXP s_tiling_q
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    int tp = Rf_asInteger(s_tiling_p);
    int tq = Rf_asInteger(s_tiling_q);
    if (tp == NA_INTEGER || tp < 0) tp = 0;
    if (tq == NA_INTEGER || tq < 0) tq = 0;
    if (plotato_add_poincare_grid(
            fig, ax, plotato_r_flag(s_show_rings), (uint32_t) tp, (uint32_t) tq
        ) != 0) {
        plotato_r_stop("failed to add Poincare grid");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_poincare_geodesics(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_edges_xy,
    SEXP s_n_edges,
    SEXP s_color,
    SEXP s_linewidth,
    SEXP s_alpha,
    SEXP s_label
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    int n_edges = Rf_asInteger(s_n_edges);
    if (n_edges == NA_INTEGER || n_edges < 0) {
        Rf_error("plotato: n_edges must be a non-negative integer");
    }
    SEXP re = PROTECT(Rf_coerceVector(s_edges_xy, REALSXP));
    if ((size_t) Rf_xlength(re) != (size_t) n_edges * 4) {
        UNPROTECT(1);
        Rf_error("plotato: edges_xy must have length 4 * n_edges");
    }

    int32_t rc = plotato_add_poincare_geodesics(
        fig, ax, REAL(re), (size_t) n_edges,
        plotato_r_opt_string(s_color), plotato_r_opt_zero(s_linewidth),
        plotato_r_opt_zero(s_alpha), plotato_r_opt_string(s_label)
    );
    UNPROTECT(1);
    if (rc != 0) {
        plotato_r_stop("failed to add Poincare geodesics");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_poincare_nodes(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_x,
    SEXP s_y,
    SEXP s_labels,
    SEXP s_color,
    SEXP s_marker_size,
    SEXP s_scale_by_conformal,
    SEXP s_label
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rx = PROTECT(Rf_coerceVector(s_x, REALSXP));
    SEXP ry = PROTECT(Rf_coerceVector(s_y, REALSXP));
    R_xlen_t n = Rf_xlength(rx);
    if (Rf_xlength(ry) != n) {
        UNPROTECT(2);
        Rf_error("plotato: x and y must have the same length");
    }
    const char *const *labels = plotato_r_str_array(s_labels, n, true, "labels");

    int32_t rc = plotato_add_poincare_nodes(
        fig, ax, REAL(rx), REAL(ry), (size_t) n, labels,
        plotato_r_opt_string(s_color), plotato_r_opt_zero(s_marker_size),
        plotato_r_flag(s_scale_by_conformal), plotato_r_opt_string(s_label)
    );
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to add Poincare nodes");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_quaternary_frame(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_azim,
    SEXP s_elev,
    SEXP s_la,
    SEXP s_lb,
    SEXP s_lc,
    SEXP s_ld
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (plotato_add_quaternary_frame(
            fig, ax, Rf_asReal(s_azim), Rf_asReal(s_elev),
            plotato_r_opt_string(s_la), plotato_r_opt_string(s_lb),
            plotato_r_opt_string(s_lc), plotato_r_opt_string(s_ld)
        ) != 0) {
        plotato_r_stop("failed to add quaternary frame");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_quaternary_scatter(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_a,
    SEXP s_b,
    SEXP s_c,
    SEXP s_d,
    SEXP s_azim,
    SEXP s_elev,
    SEXP s_color,
    SEXP s_marker_size,
    SEXP s_label
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP ra = PROTECT(Rf_coerceVector(s_a, REALSXP));
    SEXP rb = PROTECT(Rf_coerceVector(s_b, REALSXP));
    SEXP rc_v = PROTECT(Rf_coerceVector(s_c, REALSXP));
    SEXP rd = PROTECT(Rf_coerceVector(s_d, REALSXP));
    R_xlen_t n = Rf_xlength(ra);
    if (Rf_xlength(rb) != n || Rf_xlength(rc_v) != n || Rf_xlength(rd) != n) {
        UNPROTECT(4);
        Rf_error("plotato: a, b, c, and d must have the same length");
    }

    int32_t rc = plotato_add_quaternary_scatter(
        fig, ax, REAL(ra), REAL(rb), REAL(rc_v), REAL(rd), (size_t) n,
        Rf_asReal(s_azim), Rf_asReal(s_elev),
        plotato_r_opt_string(s_color), plotato_r_opt_zero(s_marker_size),
        plotato_r_opt_string(s_label)
    );
    UNPROTECT(4);
    if (rc != 0) {
        plotato_r_stop("failed to add quaternary scatter");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_quaternary_line(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_a,
    SEXP s_b,
    SEXP s_c,
    SEXP s_d,
    SEXP s_azim,
    SEXP s_elev,
    SEXP s_color,
    SEXP s_linewidth,
    SEXP s_label
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP ra = PROTECT(Rf_coerceVector(s_a, REALSXP));
    SEXP rb = PROTECT(Rf_coerceVector(s_b, REALSXP));
    SEXP rc_v = PROTECT(Rf_coerceVector(s_c, REALSXP));
    SEXP rd = PROTECT(Rf_coerceVector(s_d, REALSXP));
    R_xlen_t n = Rf_xlength(ra);
    if (Rf_xlength(rb) != n || Rf_xlength(rc_v) != n || Rf_xlength(rd) != n) {
        UNPROTECT(4);
        Rf_error("plotato: a, b, c, and d must have the same length");
    }

    int32_t rc = plotato_add_quaternary_line(
        fig, ax, REAL(ra), REAL(rb), REAL(rc_v), REAL(rd), (size_t) n,
        Rf_asReal(s_azim), Rf_asReal(s_elev),
        plotato_r_opt_string(s_color), plotato_r_opt_zero(s_linewidth),
        plotato_r_opt_string(s_label)
    );
    UNPROTECT(4);
    if (rc != 0) {
        plotato_r_stop("failed to add quaternary line");
    }
    return R_NilValue;
}

/* =========================================================================
 * Section F: Chemistry & Spectroscopy
 * ========================================================================= */

static SEXP c_plotato_add_energy_diagram(SEXP s_fig, SEXP s_ax, SEXP s_spec_json) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    const char *spec = plotato_r_req_string(s_spec_json, "spec_json");
    if (plotato_add_energy_diagram(fig, ax, spec) != 0) {
        plotato_r_stop("failed to add energy diagram");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_nmr_spectrum(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_ppm,
    SEXP s_intensity,
    SEXP s_invert_x,
    SEXP s_auto_pick,
    SEXP s_color,
    SEXP s_linewidth,
    SEXP s_label
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rp = PROTECT(Rf_coerceVector(s_ppm, REALSXP));
    SEXP ri = PROTECT(Rf_coerceVector(s_intensity, REALSXP));
    R_xlen_t n = Rf_xlength(rp);
    if (Rf_xlength(ri) != n) {
        UNPROTECT(2);
        Rf_error("plotato: ppm and intensity must have the same length");
    }

    int32_t rc = plotato_add_nmr_spectrum(
        fig, ax, REAL(rp), REAL(ri), (size_t) n,
        plotato_r_flag(s_invert_x), plotato_r_flag(s_auto_pick),
        plotato_r_opt_string(s_color), plotato_r_opt_zero(s_linewidth),
        plotato_r_opt_string(s_label)
    );
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to add NMR spectrum");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_ir_spectrum(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_wavenumber,
    SEXP s_response,
    SEXP s_transmittance,
    SEXP s_show_bands,
    SEXP s_color,
    SEXP s_linewidth,
    SEXP s_label
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rw = PROTECT(Rf_coerceVector(s_wavenumber, REALSXP));
    SEXP rr = PROTECT(Rf_coerceVector(s_response, REALSXP));
    R_xlen_t n = Rf_xlength(rw);
    if (Rf_xlength(rr) != n) {
        UNPROTECT(2);
        Rf_error("plotato: wavenumber and response must have the same length");
    }

    int32_t rc = plotato_add_ir_spectrum(
        fig, ax, REAL(rw), REAL(rr), (size_t) n,
        plotato_r_flag(s_transmittance), plotato_r_flag(s_show_bands),
        plotato_r_opt_string(s_color), plotato_r_opt_zero(s_linewidth),
        plotato_r_opt_string(s_label)
    );
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to add IR spectrum");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_ms_mirror(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_qmz,
    SEXP s_qint,
    SEXP s_rmz,
    SEXP s_rint,
    SEXP s_tol,
    SEXP s_show_cosine,
    SEXP s_show_labels,
    SEXP s_qlabel,
    SEXP s_rlabel
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rqm = PROTECT(Rf_coerceVector(s_qmz, REALSXP));
    SEXP rqi = PROTECT(Rf_coerceVector(s_qint, REALSXP));
    SEXP rrm = PROTECT(Rf_coerceVector(s_rmz, REALSXP));
    SEXP rri = PROTECT(Rf_coerceVector(s_rint, REALSXP));
    R_xlen_t nq = Rf_xlength(rqm);
    R_xlen_t nr = Rf_xlength(rrm);
    if (Rf_xlength(rqi) != nq || Rf_xlength(rri) != nr) {
        UNPROTECT(4);
        Rf_error("plotato: query and reference m/z and intensity lengths must match");
    }

    int32_t rc = plotato_add_ms_mirror(
        fig, ax, REAL(rqm), REAL(rqi), (size_t) nq,
        REAL(rrm), REAL(rri), (size_t) nr,
        plotato_r_opt_zero(s_tol),
        plotato_r_flag(s_show_cosine), plotato_r_flag(s_show_labels),
        plotato_r_opt_string(s_qlabel), plotato_r_opt_string(s_rlabel)
    );
    UNPROTECT(4);
    if (rc != 0) {
        plotato_r_stop("failed to add MS mirror plot");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_cyclic_voltammetry(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_potential,
    SEXP s_current,
    SEXP s_iupac,
    SEXP s_detect_peaks,
    SEXP s_color,
    SEXP s_linewidth,
    SEXP s_label
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rp = PROTECT(Rf_coerceVector(s_potential, REALSXP));
    SEXP rc_v = PROTECT(Rf_coerceVector(s_current, REALSXP));
    R_xlen_t n = Rf_xlength(rp);
    if (Rf_xlength(rc_v) != n) {
        UNPROTECT(2);
        Rf_error("plotato: potential and current must have the same length");
    }

    int32_t rc = plotato_add_cyclic_voltammetry(
        fig, ax, REAL(rp), REAL(rc_v), (size_t) n,
        plotato_r_flag(s_iupac), plotato_r_flag(s_detect_peaks),
        plotato_r_opt_string(s_color), plotato_r_opt_zero(s_linewidth),
        plotato_r_opt_string(s_label)
    );
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to add cyclic voltammetry");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_nyquist(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_z_real,
    SEXP s_z_imag,
    SEXP s_fit_randles,
    SEXP s_color,
    SEXP s_marker_size,
    SEXP s_label
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rr = PROTECT(Rf_coerceVector(s_z_real, REALSXP));
    SEXP ri = PROTECT(Rf_coerceVector(s_z_imag, REALSXP));
    R_xlen_t n = Rf_xlength(rr);
    if (Rf_xlength(ri) != n) {
        UNPROTECT(2);
        Rf_error("plotato: z_real and z_imag must have the same length");
    }

    int32_t rc = plotato_add_nyquist(
        fig, ax, REAL(rr), REAL(ri), (size_t) n,
        plotato_r_flag(s_fit_randles), plotato_r_opt_string(s_color),
        plotato_r_opt_zero(s_marker_size), plotato_r_opt_string(s_label)
    );
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to add Nyquist plot");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_bode_magnitude(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_freq,
    SEXP s_z_real,
    SEXP s_z_imag,
    SEXP s_color,
    SEXP s_linewidth,
    SEXP s_label
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rf = PROTECT(Rf_coerceVector(s_freq, REALSXP));
    SEXP rr = PROTECT(Rf_coerceVector(s_z_real, REALSXP));
    SEXP ri = PROTECT(Rf_coerceVector(s_z_imag, REALSXP));
    R_xlen_t n = Rf_xlength(rf);
    if (Rf_xlength(rr) != n || Rf_xlength(ri) != n) {
        UNPROTECT(3);
        Rf_error("plotato: frequencies, z_real, and z_imag must have the same length");
    }

    int32_t rc = plotato_add_bode_magnitude(
        fig, ax, REAL(rf), REAL(rr), REAL(ri), (size_t) n,
        plotato_r_opt_string(s_color), plotato_r_opt_zero(s_linewidth),
        plotato_r_opt_string(s_label)
    );
    UNPROTECT(3);
    if (rc != 0) {
        plotato_r_stop("failed to add Bode magnitude plot");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_bode_phase(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_freq,
    SEXP s_z_real,
    SEXP s_z_imag,
    SEXP s_negate_phase,
    SEXP s_show_45deg,
    SEXP s_color,
    SEXP s_linewidth,
    SEXP s_label
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rf = PROTECT(Rf_coerceVector(s_freq, REALSXP));
    SEXP rr = PROTECT(Rf_coerceVector(s_z_real, REALSXP));
    SEXP ri = PROTECT(Rf_coerceVector(s_z_imag, REALSXP));
    R_xlen_t n = Rf_xlength(rf);
    if (Rf_xlength(rr) != n || Rf_xlength(ri) != n) {
        UNPROTECT(3);
        Rf_error("plotato: frequencies, z_real, and z_imag must have the same length");
    }

    int32_t rc = plotato_add_bode_phase(
        fig, ax, REAL(rf), REAL(rr), REAL(ri), (size_t) n,
        plotato_r_flag(s_negate_phase), plotato_r_flag(s_show_45deg),
        plotato_r_opt_string(s_color), plotato_r_opt_zero(s_linewidth),
        plotato_r_opt_string(s_label)
    );
    UNPROTECT(3);
    if (rc != 0) {
        plotato_r_stop("failed to add Bode phase plot");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_arrhenius(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_temps_k,
    SEXP s_rates,
    SEXP s_log10_mode,
    SEXP s_show_ci,
    SEXP s_show_celsius,
    SEXP s_color,
    SEXP s_label
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rt = PROTECT(Rf_coerceVector(s_temps_k, REALSXP));
    SEXP rk = PROTECT(Rf_coerceVector(s_rates, REALSXP));
    R_xlen_t n = Rf_xlength(rt);
    if (Rf_xlength(rk) != n) {
        UNPROTECT(2);
        Rf_error("plotato: temperatures_k and rate_constants must have the same length");
    }

    int32_t rc = plotato_add_arrhenius(
        fig, ax, REAL(rt), REAL(rk), (size_t) n,
        plotato_r_flag(s_log10_mode), plotato_r_flag(s_show_ci),
        plotato_r_flag(s_show_celsius),
        plotato_r_opt_string(s_color), plotato_r_opt_string(s_label)
    );
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to add Arrhenius plot");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_tie_line(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_x_alpha,
    SEXP s_x_beta,
    SEXP s_temperature,
    SEXP s_x0,
    SEXP s_alpha_name,
    SEXP s_beta_name,
    SEXP s_show_brackets
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (plotato_add_tie_line(
            fig, ax, Rf_asReal(s_x_alpha), Rf_asReal(s_x_beta),
            Rf_asReal(s_temperature), Rf_asReal(s_x0),
            plotato_r_opt_string(s_alpha_name), plotato_r_opt_string(s_beta_name),
            plotato_r_flag(s_show_brackets)
        ) != 0) {
        plotato_r_stop("failed to add tie line");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_molecule2d_preset(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_name,
    SEXP s_x,
    SEXP s_y,
    SEXP s_width,
    SEXP s_height
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    const char *name = plotato_r_req_string(s_name, "name");
    if (plotato_add_molecule2d_preset(
            fig, ax, name,
            plotato_r_opt_zero(s_x), plotato_r_opt_zero(s_y),
            plotato_r_opt_zero(s_width), plotato_r_opt_zero(s_height)
        ) != 0) {
        plotato_r_stop("failed to add 2D molecule preset");
    }
    return R_NilValue;
}

/* =========================================================================
 * Section G: Bioinformatics, Clinical & Genomics
 * ========================================================================= */

static SEXP c_plotato_add_volcano(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_log2fc,
    SEXP s_pvalues,
    SEXP s_labels,
    SEXP s_fc_thresh,
    SEXP s_p_thresh,
    SEXP s_top_n
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rfc = PROTECT(Rf_coerceVector(s_log2fc, REALSXP));
    SEXP rpv = PROTECT(Rf_coerceVector(s_pvalues, REALSXP));
    R_xlen_t n = Rf_xlength(rfc);
    if (Rf_xlength(rpv) != n) {
        UNPROTECT(2);
        Rf_error("plotato: log2fc and pvalues must have the same length");
    }
    const char *const *labels = plotato_r_str_array(s_labels, n, true, "labels");
    double fc_t = (s_fc_thresh == R_NilValue) ? -1.0 : Rf_asReal(s_fc_thresh);
    if (ISNA(fc_t) || ISNAN(fc_t)) fc_t = -1.0;

    int32_t rc = plotato_add_volcano(
        fig, ax, REAL(rfc), REAL(rpv), labels, (size_t) n,
        fc_t, plotato_r_opt_zero(s_p_thresh), plotato_r_opt_size(s_top_n, "top_n_labels")
    );
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to add volcano plot");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_forest(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_labels,
    SEXP s_estimates,
    SEXP s_ci_low,
    SEXP s_ci_high,
    SEXP s_weights,
    SEXP s_null_value,
    SEXP s_show_pooled
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rest = PROTECT(Rf_coerceVector(s_estimates, REALSXP));
    SEXP rlo = PROTECT(Rf_coerceVector(s_ci_low, REALSXP));
    SEXP rhi = PROTECT(Rf_coerceVector(s_ci_high, REALSXP));
    int nprot = 3;
    R_xlen_t n = Rf_xlength(rest);
    if (Rf_xlength(rlo) != n || Rf_xlength(rhi) != n) {
        UNPROTECT(nprot);
        Rf_error("plotato: estimates, ci_low, and ci_high must have the same length");
    }
    const double *w_ptr = NULL;
    if (s_weights != R_NilValue) {
        SEXP rw = PROTECT(Rf_coerceVector(s_weights, REALSXP));
        nprot++;
        if (Rf_xlength(rw) != n) {
            UNPROTECT(nprot);
            Rf_error("plotato: weights must have the same length as estimates");
        }
        w_ptr = REAL(rw);
    }
    const char *const *labels = plotato_r_str_array(s_labels, n, true, "labels");

    int32_t rc = plotato_add_forest(
        fig, ax, labels, REAL(rest), REAL(rlo), REAL(rhi), w_ptr, (size_t) n,
        Rf_asReal(s_null_value), plotato_r_flag(s_show_pooled)
    );
    UNPROTECT(nprot);
    if (rc != 0) {
        plotato_r_stop("failed to add forest plot");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_kaplan_meier(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_times,
    SEXP s_events,
    SEXP s_lens,
    SEXP s_labels,
    SEXP s_show_ci,
    SEXP s_show_censors,
    SEXP s_show_median,
    SEXP s_show_pvalue
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rt = PROTECT(Rf_coerceVector(s_times, REALSXP));
    R_xlen_t total = Rf_xlength(rt);
    const int32_t *events = plotato_r_i32_array(s_events, total, "events");
    R_xlen_t n_groups = 0;
    const size_t *lens = plotato_r_size_array(s_lens, &n_groups, "group_lens");
    const char *const *labels = plotato_r_str_array(s_labels, n_groups, true, "group_labels");

    int32_t rc = plotato_add_kaplan_meier(
        fig, ax, REAL(rt), events, lens, labels, (size_t) n_groups,
        plotato_r_flag(s_show_ci), plotato_r_flag(s_show_censors),
        plotato_r_flag(s_show_median), plotato_r_flag(s_show_pvalue)
    );
    UNPROTECT(1);
    if (rc != 0) {
        plotato_r_stop("failed to add Kaplan-Meier plot");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_risk_table(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_group_names,
    SEXP s_eval_times,
    SEXP s_counts,
    SEXP s_colors
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (TYPEOF(s_group_names) != STRSXP) {
        Rf_error("plotato: group_names must be a character vector");
    }
    R_xlen_t n_groups = Rf_xlength(s_group_names);
    SEXP rt = PROTECT(Rf_coerceVector(s_eval_times, REALSXP));
    R_xlen_t n_times = Rf_xlength(rt);
    R_xlen_t n_counts = 0;
    const size_t *counts = plotato_r_size_array(s_counts, &n_counts, "counts");
    if (n_counts != n_groups * n_times) {
        UNPROTECT(1);
        Rf_error("plotato: counts length must equal length(group_names) * length(eval_times)");
    }
    const char *const *gnames = plotato_r_str_array(s_group_names, n_groups, false, "group_names");
    const char *const *colors = plotato_r_str_array(s_colors, n_groups, true, "colors");

    int32_t rc = plotato_add_risk_table(
        fig, ax, gnames, (size_t) n_groups, REAL(rt), (size_t) n_times, counts, colors
    );
    UNPROTECT(1);
    if (rc != 0) {
        plotato_r_stop("failed to add risk table");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_dose_response(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_doses,
    SEXP s_responses,
    SEXP s_lens,
    SEXP s_labels,
    SEXP s_show_ic50,
    SEXP s_show_replicates
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rd = PROTECT(Rf_coerceVector(s_doses, REALSXP));
    SEXP rr = PROTECT(Rf_coerceVector(s_responses, REALSXP));
    if (Rf_xlength(rd) != Rf_xlength(rr)) {
        UNPROTECT(2);
        Rf_error("plotato: doses and responses must have the same length");
    }
    R_xlen_t n_groups = 0;
    const size_t *lens = plotato_r_size_array(s_lens, &n_groups, "group_lens");
    const char *const *labels = plotato_r_str_array(s_labels, n_groups, true, "group_labels");

    int32_t rc = plotato_add_dose_response(
        fig, ax, REAL(rd), REAL(rr), lens, labels, (size_t) n_groups,
        plotato_r_flag(s_show_ic50), plotato_r_flag(s_show_replicates)
    );
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to add dose-response plot");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_manhattan(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_chroms,
    SEXP s_positions,
    SEXP s_pvalues,
    SEXP s_gw_p,
    SEXP s_sug_p
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rpos = PROTECT(Rf_coerceVector(s_positions, REALSXP));
    SEXP rpv = PROTECT(Rf_coerceVector(s_pvalues, REALSXP));
    R_xlen_t n = Rf_xlength(rpos);
    if (Rf_xlength(rpv) != n) {
        UNPROTECT(2);
        Rf_error("plotato: positions and pvalues must have the same length");
    }
    const char *const *chroms = plotato_r_str_array(s_chroms, n, false, "chroms");

    int32_t rc = plotato_add_manhattan(
        fig, ax, chroms, REAL(rpos), REAL(rpv), (size_t) n,
        plotato_r_opt_nan(s_gw_p), plotato_r_opt_nan(s_sug_p)
    );
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to add Manhattan plot");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_miami(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_ctop,
    SEXP s_ptop,
    SEXP s_pvtop,
    SEXP s_ltop,
    SEXP s_cbot,
    SEXP s_pbot,
    SEXP s_pvbot,
    SEXP s_lbot,
    SEXP s_gw_p,
    SEXP s_sug_p,
    SEXP s_top_label,
    SEXP s_bot_label
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rpt = PROTECT(Rf_coerceVector(s_ptop, REALSXP));
    SEXP rpvt = PROTECT(Rf_coerceVector(s_pvtop, REALSXP));
    SEXP rpb = PROTECT(Rf_coerceVector(s_pbot, REALSXP));
    SEXP rpvb = PROTECT(Rf_coerceVector(s_pvbot, REALSXP));
    R_xlen_t nt = Rf_xlength(rpt);
    R_xlen_t nb = Rf_xlength(rpb);
    if (Rf_xlength(rpvt) != nt || Rf_xlength(rpvb) != nb) {
        UNPROTECT(4);
        Rf_error("plotato: top/bottom positions and pvalues lengths must match");
    }
    const char *const *ctop = plotato_r_str_array(s_ctop, nt, false, "chroms_top");
    const char *const *ltop = plotato_r_str_array(s_ltop, nt, true, "labels_top");
    const char *const *cbot = plotato_r_str_array(s_cbot, nb, false, "chroms_bottom");
    const char *const *lbot = plotato_r_str_array(s_lbot, nb, true, "labels_bottom");

    int32_t rc = plotato_add_miami(
        fig, ax,
        ctop, REAL(rpt), REAL(rpvt), ltop, (size_t) nt,
        cbot, REAL(rpb), REAL(rpvb), lbot, (size_t) nb,
        plotato_r_opt_nan(s_gw_p), plotato_r_opt_nan(s_sug_p),
        plotato_r_opt_string(s_top_label), plotato_r_opt_string(s_bot_label)
    );
    UNPROTECT(4);
    if (rc != 0) {
        plotato_r_stop("failed to add Miami plot");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_scrna_dotplot(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_groups,
    SEXP s_genes,
    SEXP s_pct,
    SEXP s_mean,
    SEXP s_cmap,
    SEXP s_vmin,
    SEXP s_vmax,
    SEXP s_min_dot,
    SEXP s_max_dot,
    SEXP s_show_grid,
    SEXP s_rot
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (TYPEOF(s_groups) != STRSXP || TYPEOF(s_genes) != STRSXP) {
        Rf_error("plotato: groups and genes must be character vectors");
    }
    R_xlen_t ng = Rf_xlength(s_groups);
    R_xlen_t nk = Rf_xlength(s_genes);
    SEXP rpct = PROTECT(Rf_coerceVector(s_pct, REALSXP));
    SEXP rmean = PROTECT(Rf_coerceVector(s_mean, REALSXP));
    if (Rf_xlength(rpct) != ng * nk || Rf_xlength(rmean) != ng * nk) {
        UNPROTECT(2);
        Rf_error("plotato: pct_expressed and mean_expr must have length length(groups) * length(genes)");
    }
    const char *const *groups = plotato_r_str_array(s_groups, ng, false, "groups");
    const char *const *genes = plotato_r_str_array(s_genes, nk, false, "genes");

    int32_t rc = plotato_add_scrna_dotplot(
        fig, ax, groups, (size_t) ng, genes, (size_t) nk,
        REAL(rpct), REAL(rmean), plotato_r_opt_string(s_cmap),
        plotato_r_opt_nan(s_vmin), plotato_r_opt_nan(s_vmax),
        plotato_r_opt_zero(s_min_dot), plotato_r_opt_zero(s_max_dot),
        plotato_r_flag(s_show_grid), plotato_r_opt_zero(s_rot)
    );
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to add scRNA dotplot");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_upset_bars(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_set_names,
    SEXP s_masks,
    SEXP s_sort_by,
    SEXP s_min_count,
    SEXP s_max_intersections,
    SEXP s_show_counts
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (TYPEOF(s_set_names) != STRSXP) {
        Rf_error("plotato: set_names must be a character vector");
    }
    R_xlen_t n_sets = Rf_xlength(s_set_names);
    const char *const *snames = plotato_r_str_array(s_set_names, n_sets, false, "set_names");
    R_xlen_t n_items = 0;
    const uint64_t *masks = plotato_r_u64_array(s_masks, &n_items, "masks");

    if (plotato_add_upset_bars(
            fig, ax, snames, (size_t) n_sets, masks, (size_t) n_items,
            plotato_r_opt_string(s_sort_by),
            plotato_r_opt_size(s_min_count, "min_count"),
            plotato_r_opt_size(s_max_intersections, "max_intersections"),
            plotato_r_flag(s_show_counts)
        ) != 0) {
        plotato_r_stop("failed to add UpSet bars");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_upset_matrix(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_set_names,
    SEXP s_masks,
    SEXP s_sort_by,
    SEXP s_min_count,
    SEXP s_max_intersections,
    SEXP s_show_counts
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (TYPEOF(s_set_names) != STRSXP) {
        Rf_error("plotato: set_names must be a character vector");
    }
    R_xlen_t n_sets = Rf_xlength(s_set_names);
    const char *const *snames = plotato_r_str_array(s_set_names, n_sets, false, "set_names");
    R_xlen_t n_items = 0;
    const uint64_t *masks = plotato_r_u64_array(s_masks, &n_items, "masks");

    if (plotato_add_upset_matrix(
            fig, ax, snames, (size_t) n_sets, masks, (size_t) n_items,
            plotato_r_opt_string(s_sort_by),
            plotato_r_opt_size(s_min_count, "min_count"),
            plotato_r_opt_size(s_max_intersections, "max_intersections"),
            plotato_r_flag(s_show_counts)
        ) != 0) {
        plotato_r_stop("failed to add UpSet matrix");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_upset_set_sizes(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_set_names,
    SEXP s_masks,
    SEXP s_sort_by,
    SEXP s_min_count,
    SEXP s_max_intersections,
    SEXP s_show_counts
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    if (TYPEOF(s_set_names) != STRSXP) {
        Rf_error("plotato: set_names must be a character vector");
    }
    R_xlen_t n_sets = Rf_xlength(s_set_names);
    const char *const *snames = plotato_r_str_array(s_set_names, n_sets, false, "set_names");
    R_xlen_t n_items = 0;
    const uint64_t *masks = plotato_r_u64_array(s_masks, &n_items, "masks");

    if (plotato_add_upset_set_sizes(
            fig, ax, snames, (size_t) n_sets, masks, (size_t) n_items,
            plotato_r_opt_string(s_sort_by),
            plotato_r_opt_size(s_min_count, "min_count"),
            plotato_r_opt_size(s_max_intersections, "max_intersections"),
            plotato_r_flag(s_show_counts)
        ) != 0) {
        plotato_r_stop("failed to add UpSet set sizes");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_upset(
    SEXP s_fig,
    SEXP s_ax_bars,
    SEXP s_ax_matrix,
    SEXP s_ax_sizes,
    SEXP s_set_names,
    SEXP s_masks,
    SEXP s_sort_by,
    SEXP s_min_count,
    SEXP s_max_intersections,
    SEXP s_show_counts
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax_b = plotato_r_axis_index(s_ax_bars);
    uint32_t ax_m = plotato_r_axis_index(s_ax_matrix);
    uint32_t ax_s = plotato_r_axis_index(s_ax_sizes);
    if (TYPEOF(s_set_names) != STRSXP) {
        Rf_error("plotato: set_names must be a character vector");
    }
    R_xlen_t n_sets = Rf_xlength(s_set_names);
    const char *const *snames = plotato_r_str_array(s_set_names, n_sets, false, "set_names");
    R_xlen_t n_items = 0;
    const uint64_t *masks = plotato_r_u64_array(s_masks, &n_items, "masks");

    if (plotato_add_upset(
            fig, ax_b, ax_m, ax_s, snames, (size_t) n_sets, masks, (size_t) n_items,
            plotato_r_opt_string(s_sort_by),
            plotato_r_opt_size(s_min_count, "min_count"),
            plotato_r_opt_size(s_max_intersections, "max_intersections"),
            plotato_r_flag(s_show_counts)
        ) != 0) {
        plotato_r_stop("failed to add UpSet diagram");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_gene_track(SEXP s_fig, SEXP s_ax, SEXP s_spec_json) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    const char *spec = plotato_r_req_string(s_spec_json, "spec_json");
    if (plotato_add_gene_track(fig, ax, spec) != 0) {
        plotato_r_stop("failed to add gene track");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_phylo_tree(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_newick,
    SEXP s_layout,
    SEXP s_use_branch_lengths,
    SEXP s_show_support
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    const char *nwk = plotato_r_req_string(s_newick, "newick");
    if (plotato_add_phylo_tree(
            fig, ax, nwk, plotato_r_opt_string(s_layout),
            plotato_r_flag(s_use_branch_lengths), plotato_r_flag(s_show_support)
        ) != 0) {
        plotato_r_stop("failed to add phylogenetic tree");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_seqlogo(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_pwm,
    SEXP s_n_positions,
    SEXP s_alphabet,
    SEXP s_sample_size
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    int n_pos = Rf_asInteger(s_n_positions);
    if (n_pos == NA_INTEGER || n_pos <= 0) {
        Rf_error("plotato: n_positions must be a positive integer");
    }
    SEXP rpwm = PROTECT(Rf_coerceVector(s_pwm, REALSXP));

    int32_t rc = plotato_add_seqlogo(
        fig, ax, REAL(rpwm), (size_t) n_pos,
        plotato_r_opt_string(s_alphabet), plotato_r_opt_size(s_sample_size, "sample_size")
    );
    UNPROTECT(1);
    if (rc != 0) {
        plotato_r_stop("failed to add sequence logo");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_waterfall(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_patient_ids,
    SEXP s_change_pct,
    SEXP s_responses,
    SEXP s_sort_desc,
    SEXP s_pd_thresh,
    SEXP s_pr_thresh,
    SEXP s_show_thresholds,
    SEXP s_show_legend
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rchg = PROTECT(Rf_coerceVector(s_change_pct, REALSXP));
    R_xlen_t n = Rf_xlength(rchg);
    const char *const *pids = plotato_r_str_array(s_patient_ids, n, false, "patient_ids");
    const char *const *resps = plotato_r_str_array(s_responses, n, true, "responses");

    int32_t rc = plotato_add_waterfall(
        fig, ax, pids, REAL(rchg), resps, (size_t) n,
        plotato_r_flag(s_sort_desc),
        plotato_r_opt_nan(s_pd_thresh), plotato_r_opt_nan(s_pr_thresh),
        plotato_r_flag(s_show_thresholds), plotato_r_flag(s_show_legend)
    );
    UNPROTECT(1);
    if (rc != 0) {
        plotato_r_stop("failed to add waterfall chart");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_swimmer(SEXP s_fig, SEXP s_ax, SEXP s_spec_json) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    const char *spec = plotato_r_req_string(s_spec_json, "spec_json");
    if (plotato_add_swimmer(fig, ax, spec) != 0) {
        plotato_r_stop("failed to add swimmer plot");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_oncoprint(SEXP s_fig, SEXP s_ax, SEXP s_spec_json) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    const char *spec = plotato_r_req_string(s_spec_json, "spec_json");
    if (plotato_add_oncoprint(fig, ax, spec) != 0) {
        plotato_r_stop("failed to add OncoPrint");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_ramachandran(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_phi,
    SEXP s_psi,
    SEXP s_labels,
    SEXP s_show_crosshairs,
    SEXP s_show_regions,
    SEXP s_label_outliers,
    SEXP s_show_legend
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rphi = PROTECT(Rf_coerceVector(s_phi, REALSXP));
    SEXP rpsi = PROTECT(Rf_coerceVector(s_psi, REALSXP));
    R_xlen_t n = Rf_xlength(rphi);
    if (Rf_xlength(rpsi) != n) {
        UNPROTECT(2);
        Rf_error("plotato: phi and psi must have the same length");
    }
    const char *const *labels = plotato_r_str_array(s_labels, n, true, "labels");

    int32_t rc = plotato_add_ramachandran(
        fig, ax, REAL(rphi), REAL(rpsi), labels, (size_t) n,
        plotato_r_flag(s_show_crosshairs), plotato_r_flag(s_show_regions),
        plotato_r_flag(s_label_outliers), plotato_r_flag(s_show_legend)
    );
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to add Ramachandran plot");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_circos_ideogram(SEXP s_fig, SEXP s_ax, SEXP s_spec_json) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    const char *spec = plotato_r_req_string(s_spec_json, "spec_json");
    if (plotato_add_circos_ideogram(fig, ax, spec) != 0) {
        plotato_r_stop("failed to add Circos ideogram");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_cytometry_gate(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_x,
    SEXP s_y,
    SEXP s_gate_x,
    SEXP s_gate_y,
    SEXP s_gate_name,
    SEXP s_plot_mode,
    SEXP s_x_logicle,
    SEXP s_y_logicle,
    SEXP s_transform_gate,
    SEXP s_show_counts,
    SEXP s_show_legend,
    SEXP s_gate_color
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    SEXP rx = PROTECT(Rf_coerceVector(s_x, REALSXP));
    SEXP ry = PROTECT(Rf_coerceVector(s_y, REALSXP));
    SEXP rgx = PROTECT(Rf_coerceVector(s_gate_x, REALSXP));
    SEXP rgy = PROTECT(Rf_coerceVector(s_gate_y, REALSXP));
    R_xlen_t n = Rf_xlength(rx);
    R_xlen_t ng = Rf_xlength(rgx);
    if (Rf_xlength(ry) != n || Rf_xlength(rgy) != ng) {
        UNPROTECT(4);
        Rf_error("plotato: event and gate coordinate lengths must match");
    }

    int32_t rc = plotato_add_cytometry_gate(
        fig, ax, REAL(rx), REAL(ry), (size_t) n,
        REAL(rgx), REAL(rgy), (size_t) ng,
        plotato_r_opt_string(s_gate_name), plotato_r_opt_string(s_plot_mode),
        plotato_r_flag(s_x_logicle), plotato_r_flag(s_y_logicle),
        plotato_r_flag(s_transform_gate), plotato_r_flag(s_show_counts),
        plotato_r_flag(s_show_legend), plotato_r_opt_string(s_gate_color)
    );
    UNPROTECT(4);
    if (rc != 0) {
        plotato_r_stop("failed to add cytometry gate");
    }
    return R_NilValue;
}

/* =========================================================================
 * Section H: Streaming Telemetry & Declarative Grammar
 * ========================================================================= */

static SEXP c_plotato_add_stream_line(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_capacity,
    SEXP s_window_width,
    SEXP s_label,
    SEXP s_color,
    SEXP s_linewidth,
    SEXP s_downsample,
    SEXP s_max_points
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    uint64_t sid = plotato_add_stream_line(
        fig,
        ax,
        plotato_r_opt_size(s_capacity, "capacity"),
        plotato_r_opt_nan(s_window_width),
        plotato_r_opt_string(s_label),
        plotato_r_opt_string(s_color),
        plotato_r_opt_zero(s_linewidth),
        plotato_r_opt_string(s_downsample),
        plotato_r_opt_size(s_max_points, "max_points")
    );
    if (sid == 0) {
        plotato_r_stop("failed to register streaming line");
    }
    return Rf_ScalarReal((double) sid);
}

static SEXP c_plotato_stream_push(SEXP s_fig, SEXP s_stream_id, SEXP s_x, SEXP s_y) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint64_t sid = plotato_r_u64_scalar(s_stream_id, "stream_id");
    if (plotato_stream_push(fig, sid, Rf_asReal(s_x), Rf_asReal(s_y)) != 0) {
        plotato_r_stop("failed to push stream sample");
    }
    return R_NilValue;
}

static SEXP c_plotato_stream_push_batch(
    SEXP s_fig,
    SEXP s_stream_id,
    SEXP s_xs,
    SEXP s_ys
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint64_t sid = plotato_r_u64_scalar(s_stream_id, "stream_id");
    SEXP rx = PROTECT(Rf_coerceVector(s_xs, REALSXP));
    SEXP ry = PROTECT(Rf_coerceVector(s_ys, REALSXP));
    R_xlen_t n = Rf_xlength(rx);
    if (Rf_xlength(ry) != n) {
        UNPROTECT(2);
        Rf_error("plotato: xs and ys must have the same length");
    }
    int32_t rc = plotato_stream_push_batch(fig, sid, REAL(rx), REAL(ry), (size_t) n);
    UNPROTECT(2);
    if (rc != 0) {
        plotato_r_stop("failed to push stream batch");
    }
    return R_NilValue;
}

static SEXP c_plotato_stream_clear(SEXP s_fig, SEXP s_stream_id) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint64_t sid = plotato_r_u64_scalar(s_stream_id, "stream_id");
    if (plotato_stream_clear(fig, sid) != 0) {
        plotato_r_stop("failed to clear stream");
    }
    return R_NilValue;
}

static SEXP c_plotato_stream_sync(SEXP s_fig, SEXP s_target_points) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    int32_t rc = plotato_stream_sync(fig, plotato_r_opt_size(s_target_points, "target_points"));
    if (rc < 0) {
        plotato_r_stop("failed to sync streams");
    }
    return Rf_ScalarLogical(rc != 0 ? TRUE : FALSE);
}

static SEXP c_plotato_stream_frame_delta_json(SEXP s_fig, SEXP s_target_points) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    PlotatoBuffer buf = plotato_stream_frame_delta_json(
        fig, plotato_r_opt_size(s_target_points, "target_points")
    );
    return plotato_r_buffer_to_utf8(buf, "failed to extract stream frame delta JSON");
}

static PlotatoGrammarColumn *plotato_r_build_grammar_columns(
    SEXP s_data,
    size_t *out_n_cols,
    int *nprot_out
) {
    *out_n_cols = 0;
    if (s_data == R_NilValue) {
        return NULL;
    }
    if (TYPEOF(s_data) != VECSXP) {
        Rf_error("plotato: grammar data must be NULL, a data.frame, or a named list of columns");
    }
    R_xlen_t nc = Rf_xlength(s_data);
    if (nc == 0) {
        return NULL;
    }
    SEXP nms = Rf_getAttrib(s_data, R_NamesSymbol);
    if (nms == R_NilValue || TYPEOF(nms) != STRSXP || Rf_xlength(nms) != nc) {
        Rf_error("plotato: grammar data columns must be named");
    }

    PlotatoGrammarColumn *cols =
        (PlotatoGrammarColumn *) R_alloc((size_t) nc, sizeof(PlotatoGrammarColumn));

    for (R_xlen_t c = 0; c < nc; c++) {
        SEXP nm_elt = STRING_ELT(nms, c);
        if (nm_elt == NA_STRING) {
            Rf_error("plotato: grammar column names must not be NA");
        }
        SEXP col = VECTOR_ELT(s_data, c);
        R_xlen_t len = Rf_xlength(col);

        memset(&cols[c], 0, sizeof(PlotatoGrammarColumn));
        cols[c].name = Rf_translateCharUTF8(nm_elt);
        cols[c].len = (size_t) len;

        if (Rf_isFactor(col)) {
            SEXP ch = PROTECT(Rf_asCharacterFactor(col));
            (*nprot_out)++;
            const char **sarr = (len > 0)
                ? (const char **) R_alloc((size_t) len, sizeof(const char *))
                : NULL;
            for (R_xlen_t i = 0; i < len; i++) {
                SEXP elt = STRING_ELT(ch, i);
                sarr[i] = (elt == NA_STRING) ? NULL : Rf_translateCharUTF8(elt);
            }
            cols[c].kind = 2;
            cols[c].str_data = (const char *const *) sarr;
        } else if (TYPEOF(col) == REALSXP) {
            const double *p = REAL(col);
            uint8_t *mask = NULL;
            bool any_na = false;
            for (R_xlen_t i = 0; i < len; i++) {
                if (ISNA(p[i]) || ISNAN(p[i])) {
                    any_na = true;
                    break;
                }
            }
            if (any_na && len > 0) {
                mask = (uint8_t *) R_alloc((size_t) len, sizeof(uint8_t));
                for (R_xlen_t i = 0; i < len; i++) {
                    mask[i] = (ISNA(p[i]) || ISNAN(p[i])) ? 0 : 1;
                }
            }
            cols[c].kind = 0;
            cols[c].f64_data = p;
            cols[c].valid_mask = mask;
        } else if (TYPEOF(col) == INTSXP) {
            const int *p = INTEGER(col);
            int64_t *iarr = (len > 0) ? (int64_t *) R_alloc((size_t) len, sizeof(int64_t)) : NULL;
            uint8_t *mask = NULL;
            bool any_na = false;
            for (R_xlen_t i = 0; i < len; i++) {
                if (p[i] == NA_INTEGER) {
                    any_na = true;
                    iarr[i] = 0;
                } else {
                    iarr[i] = (int64_t) p[i];
                }
            }
            if (any_na && len > 0) {
                mask = (uint8_t *) R_alloc((size_t) len, sizeof(uint8_t));
                for (R_xlen_t i = 0; i < len; i++) {
                    mask[i] = (p[i] == NA_INTEGER) ? 0 : 1;
                }
            }
            cols[c].kind = 1;
            cols[c].i64_data = iarr;
            cols[c].valid_mask = mask;
        } else if (TYPEOF(col) == LGLSXP) {
            const int *p = LOGICAL(col);
            uint8_t *barr = (len > 0) ? (uint8_t *) R_alloc((size_t) len, sizeof(uint8_t)) : NULL;
            uint8_t *mask = NULL;
            bool any_na = false;
            for (R_xlen_t i = 0; i < len; i++) {
                if (p[i] == NA_LOGICAL) {
                    any_na = true;
                    barr[i] = 0;
                } else {
                    barr[i] = (p[i] != 0) ? 1 : 0;
                }
            }
            if (any_na && len > 0) {
                mask = (uint8_t *) R_alloc((size_t) len, sizeof(uint8_t));
                for (R_xlen_t i = 0; i < len; i++) {
                    mask[i] = (p[i] == NA_LOGICAL) ? 0 : 1;
                }
            }
            cols[c].kind = 3;
            cols[c].bool_data = barr;
            cols[c].valid_mask = mask;
        } else {
            SEXP ch = PROTECT(Rf_coerceVector(col, STRSXP));
            (*nprot_out)++;
            const char **sarr = (len > 0)
                ? (const char **) R_alloc((size_t) len, sizeof(const char *))
                : NULL;
            for (R_xlen_t i = 0; i < len; i++) {
                SEXP elt = STRING_ELT(ch, i);
                sarr[i] = (elt == NA_STRING) ? NULL : Rf_translateCharUTF8(elt);
            }
            cols[c].kind = 2;
            cols[c].str_data = (const char *const *) sarr;
        }
    }

    *out_n_cols = (size_t) nc;
    return cols;
}

static SEXP c_plotato_grammar_build_figure(SEXP s_spec_json, SEXP s_data) {
    const char *spec = plotato_r_req_string(s_spec_json, "spec_json");
    size_t n_cols = 0;
    int nprot = 0;
    PlotatoGrammarColumn *cols = plotato_r_build_grammar_columns(s_data, &n_cols, &nprot);
    PlotatoFigure *fig = plotato_grammar_build_figure(spec, cols, n_cols);
    if (nprot > 0) {
        UNPROTECT(nprot);
    }
    return plotato_r_wrap_figure(fig);
}

static SEXP c_plotato_render_grammar_spec(
    SEXP s_spec_json,
    SEXP s_data,
    SEXP s_format,
    SEXP s_dpi,
    SEXP s_as_raw
) {
    const char *spec = plotato_r_req_string(s_spec_json, "spec_json");
    const char *fmt = plotato_r_opt_string(s_format);
    double dpi = plotato_r_opt_zero(s_dpi);
    bool as_raw = Rf_asLogical(s_as_raw) == TRUE;

    size_t n_cols = 0;
    int nprot = 0;
    PlotatoGrammarColumn *cols = plotato_r_build_grammar_columns(s_data, &n_cols, &nprot);
    PlotatoBuffer buf = plotato_render_grammar_spec(spec, cols, n_cols, fmt, dpi);
    if (nprot > 0) {
        UNPROTECT(nprot);
    }
    if (as_raw) {
        return plotato_r_buffer_to_raw(buf, "failed to render grammar spec");
    }
    return plotato_r_buffer_to_utf8(buf, "failed to render grammar spec");
}

/* =========================================================================
 * Section I: Declarative Interactive Controls, Links, Brushes & Keyframes
 * ========================================================================= */

static uint32_t *plotato_r_u32_vec(SEXP s_vec, size_t *out_len) {
    if (s_vec == R_NilValue || Rf_length(s_vec) == 0) {
        *out_len = 0;
        return NULL;
    }
    SEXP coerced = PROTECT(Rf_coerceVector(s_vec, INTSXP));
    R_xlen_t n = Rf_xlength(coerced);
    uint32_t *buf = (uint32_t *) R_alloc((size_t) n, sizeof(uint32_t));
    const int *src = INTEGER(coerced);
    for (R_xlen_t i = 0; i < n; ++i) {
        if (src[i] == NA_INTEGER || src[i] < 0) {
            UNPROTECT(1);
            Rf_error("plotato: axis indices must be non-negative integers");
        }
        buf[i] = (uint32_t) src[i];
    }
    UNPROTECT(1);
    *out_len = (size_t) n;
    return buf;
}

static SEXP c_plotato_add_slider(
    SEXP s_fig,
    SEXP s_id,
    SEXP s_label,
    SEXP s_min,
    SEXP s_max,
    SEXP s_step,
    SEXP s_value,
    SEXP s_play_fps,
    SEXP s_bindings_json
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    const char *id = plotato_r_opt_string(s_id);
    const char *label = plotato_r_opt_string(s_label);
    double vmin = Rf_asReal(s_min);
    double vmax = Rf_asReal(s_max);
    double step = Rf_asReal(s_step);
    double value = Rf_asReal(s_value);
    double play_fps = Rf_asReal(s_play_fps);
    if (ISNA(play_fps) || ISNAN(play_fps)) play_fps = 0.0;
    const char *bindings_json = plotato_r_opt_string(s_bindings_json);
    if (plotato_add_slider(fig, id, label, vmin, vmax, step, value, play_fps, bindings_json) != 0) {
        plotato_r_stop("failed to add interactive slider");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_toggle(
    SEXP s_fig,
    SEXP s_id,
    SEXP s_label,
    SEXP s_value,
    SEXP s_bindings_json
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    const char *id = plotato_r_opt_string(s_id);
    const char *label = plotato_r_opt_string(s_label);
    int32_t value = Rf_asLogical(s_value) == TRUE ? 1 : 0;
    const char *bindings_json = plotato_r_opt_string(s_bindings_json);
    if (plotato_add_toggle(fig, id, label, value, bindings_json) != 0) {
        plotato_r_stop("failed to add interactive toggle");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_dropdown(
    SEXP s_fig,
    SEXP s_id,
    SEXP s_label,
    SEXP s_options_json,
    SEXP s_selected,
    SEXP s_bindings_json
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    const char *id = plotato_r_opt_string(s_id);
    const char *label = plotato_r_opt_string(s_label);
    const char *options_json = plotato_r_opt_string(s_options_json);
    const char *selected = plotato_r_opt_string(s_selected);
    const char *bindings_json = plotato_r_opt_string(s_bindings_json);
    if (plotato_add_dropdown(fig, id, label, options_json, selected, bindings_json) != 0) {
        plotato_r_stop("failed to add interactive dropdown");
    }
    return R_NilValue;
}

static SEXP c_plotato_add_keyframes(SEXP s_fig, SEXP s_track_json) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    const char *track_json = plotato_r_opt_string(s_track_json);
    if (plotato_add_keyframes(fig, track_json) != 0) {
        plotato_r_stop("failed to add interactive keyframes");
    }
    return R_NilValue;
}

static SEXP c_plotato_link_axes(
    SEXP s_fig,
    SEXP s_id,
    SEXP s_axes_ids,
    SEXP s_link_x,
    SEXP s_link_y
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    const char *id = plotato_r_opt_string(s_id);
    size_t n_axes = 0;
    uint32_t *axes_ids = plotato_r_u32_vec(s_axes_ids, &n_axes);
    int32_t link_x = Rf_asLogical(s_link_x) == TRUE ? 1 : 0;
    int32_t link_y = Rf_asLogical(s_link_y) == TRUE ? 1 : 0;
    if (plotato_link_axes(fig, id, axes_ids, n_axes, link_x, link_y) != 0) {
        plotato_r_stop("failed to link axes");
    }
    return R_NilValue;
}

static SEXP c_plotato_link_cameras(
    SEXP s_fig,
    SEXP s_id,
    SEXP s_axes_ids,
    SEXP s_sync_distance,
    SEXP s_sync_fov
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    const char *id = plotato_r_opt_string(s_id);
    size_t n_axes = 0;
    uint32_t *axes_ids = plotato_r_u32_vec(s_axes_ids, &n_axes);
    int32_t sync_distance = Rf_asLogical(s_sync_distance) == TRUE ? 1 : 0;
    int32_t sync_fov = Rf_asLogical(s_sync_fov) == TRUE ? 1 : 0;
    if (plotato_link_cameras(fig, id, axes_ids, n_axes, sync_distance, sync_fov) != 0) {
        plotato_r_stop("failed to link 3D cameras");
    }
    return R_NilValue;
}

static SEXP c_plotato_enable_brush(
    SEXP s_fig,
    SEXP s_id,
    SEXP s_axes_ids,
    SEXP s_default_mode,
    SEXP s_linked,
    SEXP s_unselected_alpha
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    const char *id = plotato_r_opt_string(s_id);
    size_t n_axes = 0;
    uint32_t *axes_ids = plotato_r_u32_vec(s_axes_ids, &n_axes);
    const char *default_mode = plotato_r_opt_string(s_default_mode);
    int32_t linked = Rf_asLogical(s_linked) == TRUE ? 1 : 0;
    double alpha = Rf_asReal(s_unselected_alpha);
    if (ISNA(alpha) || ISNAN(alpha)) alpha = 0.20;
    if (plotato_enable_brush(fig, id, axes_ids, n_axes, default_mode, linked, alpha) != 0) {
        plotato_r_stop("failed to enable selection brush");
    }
    return R_NilValue;
}

static SEXP c_plotato_set_interactive_json(SEXP s_fig, SEXP s_json) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    const char *json = plotato_r_opt_string(s_json);
    if (plotato_set_interactive_json(fig, json) != 0) {
        plotato_r_stop("failed to set interactive JSON");
    }
    return R_NilValue;
}

static SEXP c_plotato_get_interactive_json(SEXP s_fig) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    PlotatoBuffer buf = plotato_get_interactive_json(fig);
    return plotato_r_buffer_to_utf8(buf, "failed to serialize interactive spec");
}

static SEXP c_plotato_add_display_list_json(
    SEXP s_fig,
    SEXP s_ax,
    SEXP s_display_list_json,
    SEXP s_label,
    SEXP s_legend_color,
    SEXP s_zorder
) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    const char *dl_json = plotato_r_req_string(s_display_list_json, "display_list_json");
    const char *label = plotato_r_opt_string(s_label);
    const char *legend_color = plotato_r_opt_string(s_legend_color);
    int32_t zorder = INT32_MIN;
    if (s_zorder != R_NilValue) {
        double z = Rf_asReal(s_zorder);
        if (!ISNA(z) && !ISNAN(z)) {
            if (!R_FINITE(z) || z < (double) INT32_MIN || z > (double) INT32_MAX) {
                Rf_error("plotato: `zorder` must be a finite 32-bit integer or NULL");
            }
            zorder = (int32_t) llround(z);
        }
    }
    if (plotato_add_display_list_json(fig, ax, dl_json, label, legend_color, zorder) != 0) {
        plotato_r_stop("failed to add display list JSON");
    }
    return R_NilValue;
}

/* =========================================================================
 * R Native Routine Registration
 * ========================================================================= */

static const R_CallMethodDef CallEntries[] = {
    /* Core */
    {"plotato_figure_new", (DL_FUNC) &c_plotato_figure_new, 5},
    {"plotato_figure_from_json", (DL_FUNC) &c_plotato_figure_from_json, 1},
    {"plotato_figure_to_json", (DL_FUNC) &c_plotato_figure_to_json, 1},
    {"plotato_figure_apply_patch", (DL_FUNC) &c_plotato_figure_apply_patch, 2},
    {"plotato_set_theme", (DL_FUNC) &c_plotato_set_theme, 2},
    {"plotato_figure_set_suptitle", (DL_FUNC) &c_plotato_figure_set_suptitle, 2},
    {"plotato_figure_set_spacing", (DL_FUNC) &c_plotato_figure_set_spacing, 3},
    {"plotato_apply_journal_preset", (DL_FUNC) &c_plotato_apply_journal_preset, 4},
    {"plotato_register_font_file", (DL_FUNC) &c_plotato_register_font_file, 1},
    {"plotato_register_font_dir", (DL_FUNC) &c_plotato_register_font_dir, 1},
    {"plotato_add_line_styled", (DL_FUNC) &c_plotato_add_line_styled, 11},
    {"plotato_add_scatter_styled", (DL_FUNC) &c_plotato_add_scatter_styled, 11},
    {"plotato_add_bar_styled", (DL_FUNC) &c_plotato_add_bar_styled, 11},
    {"plotato_add_hist", (DL_FUNC) &c_plotato_add_hist, 7},
    {"plotato_add_heatmap_styled", (DL_FUNC) &c_plotato_add_heatmap_styled, 11},
    {"plotato_add_errorbar", (DL_FUNC) &c_plotato_add_errorbar, 8},
    {"plotato_add_fill_between", (DL_FUNC) &c_plotato_add_fill_between, 8},
    {"plotato_add_contour", (DL_FUNC) &c_plotato_add_contour, 13},
    {"plotato_add_annotation", (DL_FUNC) &c_plotato_add_annotation, 7},
    {"plotato_format_axes", (DL_FUNC) &c_plotato_format_axes, 5},
    {"plotato_set_axes_limits", (DL_FUNC) &c_plotato_set_axes_limits, 6},
    {"plotato_set_axes_spine_bounds", (DL_FUNC) &c_plotato_set_axes_spine_bounds, 6},
    {"plotato_set_axes_scale", (DL_FUNC) &c_plotato_set_axes_scale, 4},
    {"plotato_set_axes_grid", (DL_FUNC) &c_plotato_set_axes_grid, 3},
    {"plotato_set_axes_inbounds", (DL_FUNC) &c_plotato_set_axes_inbounds, 3},
    {"plotato_add_legend", (DL_FUNC) &c_plotato_add_legend, 3},
    {"plotato_add_colorbar", (DL_FUNC) &c_plotato_add_colorbar, 7},
    {"plotato_compose_h", (DL_FUNC) &c_plotato_compose_h, 2},
    {"plotato_compose_v", (DL_FUNC) &c_plotato_compose_v, 2},
    {"plotato_figure_check_json", (DL_FUNC) &c_plotato_figure_check_json, 4},
    {"plotato_figure_to_cvd_png", (DL_FUNC) &c_plotato_figure_to_cvd_png, 4},
    {"plotato_render_svg", (DL_FUNC) &c_plotato_render_svg, 1},
    {"plotato_render_pdf", (DL_FUNC) &c_plotato_render_pdf, 1},
    {"plotato_render_png", (DL_FUNC) &c_plotato_render_png, 3},
    {"plotato_render_tiff", (DL_FUNC) &c_plotato_render_tiff, 5},
    {"plotato_render_html", (DL_FUNC) &c_plotato_render_html, 2},
    {"plotato_geo_projection_names", (DL_FUNC) &c_plotato_geo_projection_names, 0},
    {"plotato_format_chem_formula", (DL_FUNC) &c_plotato_format_chem_formula, 1},
    /* Section A: Axes, Guides, Layout, Composition & CVD */
    {"plotato_set_axes_date_format", (DL_FUNC) &c_plotato_set_axes_date_format, 5},
    {"plotato_add_series_colorbar", (DL_FUNC) &c_plotato_add_series_colorbar, 5},
    {"plotato_add_card", (DL_FUNC) &c_plotato_add_card, 9},
    {"plotato_add_adjusted_labels", (DL_FUNC) &c_plotato_add_adjusted_labels, 18},
    {"plotato_compose_grid", (DL_FUNC) &c_plotato_compose_grid, 8},
    {"plotato_figure_axes_at_cell", (DL_FUNC) &c_plotato_figure_axes_at_cell, 3},
    {"plotato_configure_broken_axes", (DL_FUNC) &c_plotato_configure_broken_axes, 7},
    {"plotato_simulate_cvd_rgb", (DL_FUNC) &c_plotato_simulate_cvd_rgb, 5},
    /* Section B: Statistical, Distribution, Flow & Multivariate */
    {"plotato_add_beeswarm", (DL_FUNC) &c_plotato_add_beeswarm, 8},
    {"plotato_add_grouped_boxplot", (DL_FUNC) &c_plotato_add_grouped_boxplot, 10},
    {"plotato_add_grouped_violin", (DL_FUNC) &c_plotato_add_grouped_violin, 10},
    {"plotato_add_raincloud", (DL_FUNC) &c_plotato_add_raincloud, 10},
    {"plotato_add_ridgeline", (DL_FUNC) &c_plotato_add_ridgeline, 9},
    {"plotato_add_treemap", (DL_FUNC) &c_plotato_add_treemap, 6},
    {"plotato_add_sankey", (DL_FUNC) &c_plotato_add_sankey, 9},
    {"plotato_add_curved_quiver", (DL_FUNC) &c_plotato_add_curved_quiver, 8},
    {"plotato_add_qqplot", (DL_FUNC) &c_plotato_add_qqplot, 5},
    {"plotato_add_bland_altman", (DL_FUNC) &c_plotato_add_bland_altman, 6},
    {"plotato_add_chord", (DL_FUNC) &c_plotato_add_chord, 7},
    {"plotato_add_parallel_coords", (DL_FUNC) &c_plotato_add_parallel_coords, 9},
    {"plotato_add_radar", (DL_FUNC) &c_plotato_add_radar, 10},
    {"plotato_welch_ttest_pvalue", (DL_FUNC) &c_plotato_welch_ttest_pvalue, 2},
    {"plotato_mann_whitney_u_pvalue", (DL_FUNC) &c_plotato_mann_whitney_u_pvalue, 2},
    {"plotato_add_stat_bracket", (DL_FUNC) &c_plotato_add_stat_bracket, 7},
    {"plotato_hierarchical_cluster_order", (DL_FUNC) &c_plotato_hierarchical_cluster_order, 5},
    {"plotato_add_dendrogram", (DL_FUNC) &c_plotato_add_dendrogram, 10},
    /* Section C: Datashader & Dynamical Systems */
    {"plotato_add_datashade_points", (DL_FUNC) &c_plotato_add_datashade_points, 13},
    {"plotato_add_datashade_lines", (DL_FUNC) &c_plotato_add_datashade_lines, 13},
    {"plotato_add_datashade_categorical", (DL_FUNC) &c_plotato_add_datashade_categorical, 12},
    {"plotato_add_fixed_points", (DL_FUNC) &c_plotato_add_fixed_points, 8},
    {"plotato_add_bifurcation", (DL_FUNC) &c_plotato_add_bifurcation, 8},
    {"plotato_add_trajectory", (DL_FUNC) &c_plotato_add_trajectory, 8},
    /* Section D: Geo & Cartography */
    {"plotato_set_axes_geo", (DL_FUNC) &c_plotato_set_axes_geo, 5},
    {"plotato_set_basemap", (DL_FUNC) &c_plotato_set_basemap, 3},
    {"plotato_add_country_choropleth", (DL_FUNC) &c_plotato_add_country_choropleth, 8},
    {"plotato_add_geojson_choropleth", (DL_FUNC) &c_plotato_add_geojson_choropleth, 8},
    {"plotato_add_great_circle", (DL_FUNC) &c_plotato_add_great_circle, 10},
    {"plotato_add_tissot", (DL_FUNC) &c_plotato_add_tissot, 7},
    {"plotato_add_north_arrow", (DL_FUNC) &c_plotato_add_north_arrow, 6},
    {"plotato_add_geo_scalebar", (DL_FUNC) &c_plotato_add_geo_scalebar, 6},
    {"plotato_add_geo_raster", (DL_FUNC) &c_plotato_add_geo_raster, 17},
    /* Section E: Scientific Projections & Coordinate Systems */
    {"plotato_set_ternary", (DL_FUNC) &c_plotato_set_ternary, 7},
    {"plotato_add_ternary_scatter", (DL_FUNC) &c_plotato_add_ternary_scatter, 7},
    {"plotato_add_stereonet_grid", (DL_FUNC) &c_plotato_add_stereonet_grid, 5},
    {"plotato_add_stereonet_planes", (DL_FUNC) &c_plotato_add_stereonet_planes, 7},
    {"plotato_add_stereonet_poles", (DL_FUNC) &c_plotato_add_stereonet_poles, 7},
    {"plotato_add_stereonet_small_circle", (DL_FUNC) &c_plotato_add_stereonet_small_circle, 8},
    {"plotato_add_ipf_triangle", (DL_FUNC) &c_plotato_add_ipf_triangle, 10},
    {"plotato_add_smith_grid", (DL_FUNC) &c_plotato_add_smith_grid, 4},
    {"plotato_add_smith_impedance", (DL_FUNC) &c_plotato_add_smith_impedance, 8},
    {"plotato_add_skewt_grid", (DL_FUNC) &c_plotato_add_skewt_grid, 6},
    {"plotato_add_skewt_sounding", (DL_FUNC) &c_plotato_add_skewt_sounding, 7},
    {"plotato_add_poincare_grid", (DL_FUNC) &c_plotato_add_poincare_grid, 5},
    {"plotato_add_poincare_geodesics", (DL_FUNC) &c_plotato_add_poincare_geodesics, 8},
    {"plotato_add_poincare_nodes", (DL_FUNC) &c_plotato_add_poincare_nodes, 9},
    {"plotato_add_quaternary_frame", (DL_FUNC) &c_plotato_add_quaternary_frame, 8},
    {"plotato_add_quaternary_scatter", (DL_FUNC) &c_plotato_add_quaternary_scatter, 11},
    {"plotato_add_quaternary_line", (DL_FUNC) &c_plotato_add_quaternary_line, 11},
    /* Section F: Chemistry & Spectroscopy */
    {"plotato_add_energy_diagram", (DL_FUNC) &c_plotato_add_energy_diagram, 3},
    {"plotato_add_nmr_spectrum", (DL_FUNC) &c_plotato_add_nmr_spectrum, 9},
    {"plotato_add_ir_spectrum", (DL_FUNC) &c_plotato_add_ir_spectrum, 9},
    {"plotato_add_ms_mirror", (DL_FUNC) &c_plotato_add_ms_mirror, 11},
    {"plotato_add_cyclic_voltammetry", (DL_FUNC) &c_plotato_add_cyclic_voltammetry, 9},
    {"plotato_add_nyquist", (DL_FUNC) &c_plotato_add_nyquist, 8},
    {"plotato_add_bode_magnitude", (DL_FUNC) &c_plotato_add_bode_magnitude, 8},
    {"plotato_add_bode_phase", (DL_FUNC) &c_plotato_add_bode_phase, 10},
    {"plotato_add_arrhenius", (DL_FUNC) &c_plotato_add_arrhenius, 9},
    {"plotato_add_tie_line", (DL_FUNC) &c_plotato_add_tie_line, 9},
    {"plotato_add_molecule2d_preset", (DL_FUNC) &c_plotato_add_molecule2d_preset, 7},
    /* Section G: Bioinformatics, Clinical & Genomics */
    {"plotato_add_volcano", (DL_FUNC) &c_plotato_add_volcano, 8},
    {"plotato_add_forest", (DL_FUNC) &c_plotato_add_forest, 9},
    {"plotato_add_kaplan_meier", (DL_FUNC) &c_plotato_add_kaplan_meier, 10},
    {"plotato_add_risk_table", (DL_FUNC) &c_plotato_add_risk_table, 6},
    {"plotato_add_dose_response", (DL_FUNC) &c_plotato_add_dose_response, 8},
    {"plotato_add_manhattan", (DL_FUNC) &c_plotato_add_manhattan, 7},
    {"plotato_add_miami", (DL_FUNC) &c_plotato_add_miami, 14},
    {"plotato_add_scrna_dotplot", (DL_FUNC) &c_plotato_add_scrna_dotplot, 13},
    {"plotato_add_upset_bars", (DL_FUNC) &c_plotato_add_upset_bars, 8},
    {"plotato_add_upset_matrix", (DL_FUNC) &c_plotato_add_upset_matrix, 8},
    {"plotato_add_upset_set_sizes", (DL_FUNC) &c_plotato_add_upset_set_sizes, 8},
    {"plotato_add_upset", (DL_FUNC) &c_plotato_add_upset, 10},
    {"plotato_add_gene_track", (DL_FUNC) &c_plotato_add_gene_track, 3},
    {"plotato_add_phylo_tree", (DL_FUNC) &c_plotato_add_phylo_tree, 6},
    {"plotato_add_seqlogo", (DL_FUNC) &c_plotato_add_seqlogo, 6},
    {"plotato_add_waterfall", (DL_FUNC) &c_plotato_add_waterfall, 10},
    {"plotato_add_swimmer", (DL_FUNC) &c_plotato_add_swimmer, 3},
    {"plotato_add_oncoprint", (DL_FUNC) &c_plotato_add_oncoprint, 3},
    {"plotato_add_ramachandran", (DL_FUNC) &c_plotato_add_ramachandran, 9},
    {"plotato_add_circos_ideogram", (DL_FUNC) &c_plotato_add_circos_ideogram, 3},
    {"plotato_add_cytometry_gate", (DL_FUNC) &c_plotato_add_cytometry_gate, 14},
    /* Section H: Streaming Telemetry & Declarative Grammar */
    {"plotato_add_stream_line", (DL_FUNC) &c_plotato_add_stream_line, 9},
    {"plotato_stream_push", (DL_FUNC) &c_plotato_stream_push, 4},
    {"plotato_stream_push_batch", (DL_FUNC) &c_plotato_stream_push_batch, 4},
    {"plotato_stream_clear", (DL_FUNC) &c_plotato_stream_clear, 2},
    {"plotato_stream_sync", (DL_FUNC) &c_plotato_stream_sync, 2},
    {"plotato_stream_frame_delta_json", (DL_FUNC) &c_plotato_stream_frame_delta_json, 2},
    {"plotato_grammar_build_figure", (DL_FUNC) &c_plotato_grammar_build_figure, 2},
    {"plotato_render_grammar_spec", (DL_FUNC) &c_plotato_render_grammar_spec, 5},
    /* Section I: Declarative Interactive Controls, Links, Brushes & Keyframes */
    {"plotato_add_slider", (DL_FUNC) &c_plotato_add_slider, 9},
    {"plotato_add_toggle", (DL_FUNC) &c_plotato_add_toggle, 5},
    {"plotato_add_dropdown", (DL_FUNC) &c_plotato_add_dropdown, 6},
    {"plotato_add_keyframes", (DL_FUNC) &c_plotato_add_keyframes, 2},
    {"plotato_link_axes", (DL_FUNC) &c_plotato_link_axes, 5},
    {"plotato_link_cameras", (DL_FUNC) &c_plotato_link_cameras, 5},
    {"plotato_enable_brush", (DL_FUNC) &c_plotato_enable_brush, 6},
    {"plotato_set_interactive_json", (DL_FUNC) &c_plotato_set_interactive_json, 2},
    {"plotato_get_interactive_json", (DL_FUNC) &c_plotato_get_interactive_json, 1},
    /* Section J: Custom DisplayList Recipes */
    {"plotato_add_display_list_json", (DL_FUNC) &c_plotato_add_display_list_json, 6},
    {NULL, NULL, 0}
};

void R_init_plotato(DllInfo *dll) {
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
    R_forceSymbols(dll, TRUE);
}
