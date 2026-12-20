// AUTO-GENERATED from schema/api_ops.json by tools/gen_bindings.py — DO NOT EDIT.

#ifndef PLOTATO_OPS_H
#define PLOTATO_OPS_H

#include <stddef.h>
#include <stdint.h>
#include "plotato.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Draw a 1D line series on an axes. */
int32_t plotato_axes_plot(
    PlotatoFigure *fig,
    uint32_t axes_idx,
    const double *x,
    size_t x_len,
    const double *y,
    size_t y_len,
    const char *label,
    const char *color,
    double linewidth
);

/** Draw a 2D scatter series on an axes. */
int32_t plotato_axes_scatter(
    PlotatoFigure *fig,
    uint32_t axes_idx,
    const double *x,
    size_t x_len,
    const double *y,
    size_t y_len,
    const char *label,
    const char *color,
    double size
);

/** Draw vertical bars at x positions with given heights. */
int32_t plotato_axes_bar(
    PlotatoFigure *fig,
    uint32_t axes_idx,
    const double *x,
    size_t x_len,
    const double *height,
    size_t height_len,
    double width,
    const char *label,
    const char *color
);

/** Draw a 2D colormapped matrix heatmap. */
int32_t plotato_axes_heatmap(
    PlotatoFigure *fig,
    uint32_t axes_idx,
    const double *values,
    size_t values_len,
    size_t nrows,
    size_t ncols,
    const char *cmap
);

/** Compute and draw a 1D histogram in Rust. */
int32_t plotato_axes_histogram(
    PlotatoFigure *fig,
    uint32_t axes_idx,
    const double *values,
    size_t values_len,
    size_t bins,
    const char *label
);

/** Draw RK4 streamline-integrated curved vector arrows. */
int32_t plotato_axes_curved_quiver(
    PlotatoFigure *fig,
    uint32_t axes_idx,
    const double *x,
    size_t x_len,
    const double *y,
    size_t y_len,
    const double *u,
    size_t u_len,
    const double *v,
    size_t v_len,
    double density,
    const char *color
);

/** Project barycentric (t, l, r) points onto an equilateral ternary simplex and plot as scatter markers. */
int32_t plotato_axes_ternary_scatter(
    PlotatoFigure *fig,
    uint32_t axes_idx,
    const double *t,
    size_t t_len,
    const double *l,
    size_t l_len,
    const double *r,
    size_t r_len,
    const char *color,
    double size
);

/** Draw a rounded callout card with optional shadow, accent bar, title, and wrapped body. */
int32_t plotato_axes_card(
    PlotatoFigure *fig,
    uint32_t axes_idx,
    double x,
    double y,
    double width,
    double height,
    const char *title,
    const char *body,
    const char *accent
);

#ifdef __cplusplus
}
#endif

#endif /* PLOTATO_OPS_H */
