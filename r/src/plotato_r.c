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

static uint32_t plotato_r_axis_index(SEXP s_ax) {
    int ax = Rf_asInteger(s_ax);
    if (ax == NA_INTEGER || ax < 0) {
        Rf_error("plotato: axis index must be a non-negative integer");
    }
    return (uint32_t) ax;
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
    double width = Rf_asReal(s_width);
    double height = Rf_asReal(s_height);
    double dpi = Rf_asReal(s_dpi);
    if (ISNA(width) || ISNAN(width)) width = 0.0;
    if (ISNA(height) || ISNAN(height)) height = 0.0;
    if (ISNA(dpi) || ISNAN(dpi)) dpi = 0.0;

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
    const char *json = plotato_r_opt_string(s_json);
    if (json == NULL) {
        Rf_error("plotato: json must be a non-NA length-1 character string");
    }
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
    const char *patch = plotato_r_opt_string(s_patch);
    if (patch == NULL) {
        Rf_error("plotato: patch_json must be a non-NA length-1 character string");
    }
    if (plotato_figure_apply_patch(fig, patch) != 0) {
        plotato_r_stop("failed to apply JSON patch");
    }
    return R_NilValue;
}

static SEXP c_plotato_set_theme(SEXP s_fig, SEXP s_theme) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    const char *theme = plotato_r_opt_string(s_theme);
    if (theme == NULL) {
        Rf_error("plotato: theme must be a non-NA length-1 character string");
    }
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
    double wspace = Rf_asReal(s_wspace);
    double hspace = Rf_asReal(s_hspace);
    if (plotato_figure_set_spacing(fig, wspace, hspace) != 0) {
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
    const char *name = plotato_r_opt_string(s_name);
    if (name == NULL) {
        Rf_error("plotato: journal preset name must be a non-NA length-1 string");
    }
    double columns = Rf_asReal(s_columns);
    double aspect = Rf_asReal(s_aspect);
    if (plotato_apply_journal_preset(fig, name, columns, aspect) != 0) {
        plotato_r_stop("failed to apply journal preset");
    }
    return R_NilValue;
}

static SEXP c_plotato_register_font_file(SEXP s_path) {
    const char *path = plotato_r_opt_string(s_path);
    if (path == NULL) {
        Rf_error("plotato: font path must be a non-NA length-1 string");
    }
    int32_t rc = plotato_register_font_file(path);
    if (rc < 0) {
        plotato_r_stop("failed to register font file");
    }
    return Rf_ScalarInteger((int) rc);
}

static SEXP c_plotato_register_font_dir(SEXP s_dir) {
    const char *dir = plotato_r_opt_string(s_dir);
    if (dir == NULL) {
        Rf_error("plotato: font directory must be a non-NA length-1 string");
    }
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
    R_xlen_t ny = Rf_xlength(ry);
    if (nx != ny) {
        UNPROTECT(2);
        Rf_error("plotato: x and y must have the same length");
    }

    const char *label = plotato_r_opt_string(s_label);
    const char *color = plotato_r_opt_string(s_color);
    double linewidth = Rf_asReal(s_linewidth);
    if (ISNA(linewidth) || ISNAN(linewidth)) linewidth = 0.0;

    PlotatoLineOpts opts;
    opts.linestyle = plotato_r_opt_string(s_linestyle);
    opts.marker = plotato_r_opt_string(s_marker);
    opts.alpha = Rf_asReal(s_alpha);
    if (ISNA(opts.alpha) || ISNAN(opts.alpha)) opts.alpha = 0.0;
    opts.step = plotato_r_opt_string(s_step);

    int32_t rc = plotato_add_line_styled(
        fig,
        ax,
        REAL(rx),
        REAL(ry),
        (size_t) nx,
        label,
        color,
        linewidth,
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
    R_xlen_t ny = Rf_xlength(ry);
    if (nx != ny) {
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

    double size = Rf_asReal(s_size);
    if (ISNA(size) || ISNAN(size)) size = 0.0;

    PlotatoScatterOpts opts;
    opts.marker = plotato_r_opt_string(s_marker);
    opts.alpha = Rf_asReal(s_alpha);
    if (ISNA(opts.alpha) || ISNAN(opts.alpha)) opts.alpha = 0.0;
    opts.c_values = c_ptr;
    opts.cmap = plotato_r_opt_string(s_cmap);

    int32_t rc = plotato_add_scatter_styled(
        fig,
        ax,
        REAL(rx),
        REAL(ry),
        (size_t) nx,
        size,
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
    R_xlen_t nh = Rf_xlength(rh);
    if (nx != nh) {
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

    const char **cats_ptr = NULL;
    if (s_cat_labels != R_NilValue) {
        if (TYPEOF(s_cat_labels) != STRSXP || Rf_xlength(s_cat_labels) != nx) {
            UNPROTECT(nprot);
            Rf_error("plotato: category_labels must be a character vector matching x length");
        }
        if (nx > 0) {
            cats_ptr = (const char **) R_alloc((size_t) nx, sizeof(const char *));
            for (R_xlen_t i = 0; i < nx; i++) {
                SEXP elt = STRING_ELT(s_cat_labels, i);
                cats_ptr[i] = (elt == NA_STRING) ? "" : Rf_translateCharUTF8(elt);
            }
        }
    }

    double width = Rf_asReal(s_width);
    if (ISNA(width) || ISNAN(width)) width = 0.0;

    PlotatoBarOpts opts;
    opts.horizontal = Rf_asLogical(s_horizontal) == TRUE ? 1 : 0;
    opts.bottoms = bottoms_ptr;
    opts.hatch = plotato_r_opt_string(s_hatch);
    opts.category_labels = cats_ptr;

    int32_t rc = plotato_add_bar_styled(
        fig,
        ax,
        REAL(rx),
        REAL(rh),
        (size_t) nx,
        width,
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
    int32_t density = Rf_asLogical(s_density) == TRUE ? 1 : 0;

    int32_t rc = plotato_add_hist(
        fig,
        ax,
        REAL(rv),
        (size_t) Rf_xlength(rv),
        (size_t) bins_i,
        density,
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
    opts.origin_lower = Rf_asLogical(s_origin_lower) == TRUE ? 1 : 0;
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

    double lw = Rf_asReal(s_linewidth);
    if (ISNA(lw) || ISNAN(lw)) lw = 0.0;

    int32_t rc = plotato_add_errorbar(
        fig,
        ax,
        REAL(rx),
        REAL(ry),
        yerr_ptr,
        (size_t) nx,
        plotato_r_opt_string(s_label),
        plotato_r_opt_string(s_color),
        lw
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

    double alpha = Rf_asReal(s_alpha);
    if (ISNA(alpha) || ISNAN(alpha)) alpha = 0.0;

    int32_t rc = plotato_add_fill_between(
        fig,
        ax,
        REAL(rx),
        REAL(ry1),
        y2_ptr,
        (size_t) nx,
        plotato_r_opt_string(s_label),
        plotato_r_opt_string(s_color),
        alpha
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

    int32_t filled = Rf_asLogical(s_filled) == TRUE ? 1 : 0;
    double alpha = Rf_asReal(s_alpha);
    if (ISNA(alpha) || ISNAN(alpha)) alpha = 0.0;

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
        filled,
        plotato_r_opt_string(s_extend),
        plotato_r_opt_string(s_cmap),
        alpha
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
    const char *text = plotato_r_opt_string(s_text);
    if (text == NULL) {
        Rf_error("plotato: annotation text must be a non-NA length-1 string");
    }
    double x = Rf_asReal(s_x);
    double y = Rf_asReal(s_y);
    double fontsize = Rf_asReal(s_fontsize);
    if (ISNA(fontsize) || ISNAN(fontsize)) fontsize = 0.0;

    if (plotato_add_annotation(
            fig, ax, text, x, y, fontsize, plotato_r_opt_string(s_color)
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
    int32_t vis = Rf_asLogical(s_visible) == TRUE ? 1 : 0;
    if (plotato_set_axes_grid(fig, ax, vis) != 0) {
        plotato_r_stop("failed to set axes grid");
    }
    return R_NilValue;
}

static SEXP c_plotato_set_axes_inbounds(SEXP s_fig, SEXP s_ax, SEXP s_inbounds) {
    PlotatoFigure *fig = plotato_r_unwrap_figure(s_fig);
    uint32_t ax = plotato_r_axis_index(s_ax);
    int32_t ib = Rf_asLogical(s_inbounds) == TRUE ? 1 : 0;
    if (plotato_set_axes_inbounds(fig, ax, ib) != 0) {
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
        if (elt == R_NilValue) {
            ptrs[i] = NULL;
        } else {
            ptrs[i] = plotato_r_unwrap_figure(elt);
        }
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
    double min_font_pt = Rf_asReal(s_min_font_pt);
    if (ISNA(min_font_pt)) min_font_pt = 0.0;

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
    double dpi = Rf_asReal(s_dpi);
    if (ISNA(dpi) || ISNAN(dpi)) dpi = 0.0;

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
    double dpi = Rf_asReal(s_dpi);
    if (ISNA(dpi) || ISNAN(dpi)) dpi = 0.0;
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
    double dpi = Rf_asReal(s_dpi);
    if (ISNA(dpi) || ISNAN(dpi)) dpi = 0.0;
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
    const char *expr = plotato_r_opt_string(s_expr);
    if (expr == NULL) {
        Rf_error("plotato: formula expression must be a non-NA length-1 string");
    }
    PlotatoBuffer buf = plotato_format_chem_formula(expr);
    return plotato_r_buffer_to_utf8(buf, "failed to format chemical formula");
}

static const R_CallMethodDef CallEntries[] = {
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
    {NULL, NULL, 0}
};

void R_init_plotato(DllInfo *dll) {
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
    R_forceSymbols(dll, TRUE);
}
