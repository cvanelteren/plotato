//! PDF publication rendering hook for [`plotato_core::SeriesSpec::Layer`] in 3D axes.
//!
//! Lowers all 3D layers (and coexisting legacy 3D series in a mixed axes) via
//! `plotato_core::scene3d`, flattens them into a [`plotato_core::DisplayList`], and paints
//! that list through the shared PDF display-list painter so panes, edges, ticks, labels,
//! and colorbars remain vector.

use super::display_list::paint_display_list_in_rect;
use super::prelude::*;
use super::primitives::with_rect_clip;
use plotato_core::display_list::DisplayRect;
use plotato_core::scene3d::Frame3D;
use plotato_core::scene3d::flatten::{flatten, lower_axes_3d_content};

/// Return `true` when `ax` contains at least one [`SeriesSpec::Layer`].
#[inline]
pub(super) fn has_layer_series(ax: &AxesSpec) -> bool {
    ax.series.iter().any(|s| matches!(s, SeriesSpec::Layer(_)))
}

/// Flatten and paint 3D layer content for `ax` clipped to `ax_layout.plot_box`.
pub(super) fn render_axes_3d_layers(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    ax_layout: &AxesLayout,
    cam: &Camera3D,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let pb = ax_layout.plot_box;
    let z_bounds = ax_layout.z_bounds.unwrap_or((-1.0, 1.0));
    let frame = Frame3D::from_axes_bounds(
        cam.clone(),
        DisplayRect::new(pb.x, pb.y, pb.width, pb.height),
        ax_layout.x_bounds,
        ax_layout.y_bounds,
        z_bounds,
        [
            ax.config.xscale.clone(),
            ax.config.yscale.clone(),
            ax.config.zscale.clone(),
        ],
        ax.config.invert_x,
        ax.config.invert_y,
    );

    let content = lower_axes_3d_content(
        spec,
        ax,
        &frame,
        &theme.cmap_sequential,
        theme.marker_size,
        theme.axes_edgecolor,
    )
    .map_err(|e| PdfError::Generation(e.to_string()))?;

    let opts = ax.config.scene3d.unwrap_or_default();
    let dl =
        flatten(&content, &frame, &opts, "pdf").map_err(|e| PdfError::Generation(e.to_string()))?;

    with_rect_clip(surface, pb, |surface| {
        paint_display_list_in_rect(surface, &dl, pb, HatchPattern::None, theme, fonts)
    })
}
