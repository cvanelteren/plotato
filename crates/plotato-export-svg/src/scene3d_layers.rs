//! SVG publication rendering hook for [`plotato_core::SeriesSpec::Layer`] in 3D axes.
//!
//! Lowers all 3D layers (plus any coexisting legacy 3D series in a mixed axes) via
//! `plotato_core::scene3d`, flattens them into a [`plotato_core::DisplayList`], and paints
//! that list through the shared SVG display-list painter so axes panes, grid, ticks, math
//! labels, and colorbars remain 100% vector.

use crate::SvgError;
use crate::display_list::paint_display_list_in_rect;
use crate::hatch::HatchRegistry;
use plotato_core::display_list::DisplayRect;
use plotato_core::scene3d::Frame3D;
use plotato_core::scene3d::flatten::{flatten, lower_axes_3d_content};
use plotato_core::{AxesSpec, Camera3D, FigureSpec, SeriesSpec};
use plotato_layout::AxesLayout;
use plotato_style::{HatchPattern, Theme};
use std::fmt::Write as _;

/// Return `true` when `ax` contains at least one [`SeriesSpec::Layer`].
#[inline]
pub(crate) fn has_layer_series(ax: &AxesSpec) -> bool {
    ax.series.iter().any(|s| matches!(s, SeriesSpec::Layer(_)))
}

/// Flatten and emit 3D layer content for `ax` inside `<g clip-path="url(#clip_id)">`.
pub(crate) fn render_axes_3d_layers(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    cam: &Camera3D,
    theme: &Theme,
    clip_id: &str,
) -> Result<(), SvgError> {
    let pb = al.plot_box;
    let z_bounds = al.z_bounds.unwrap_or((0.0, 1.0));
    let frame = Frame3D::from_axes_bounds(
        cam.clone(),
        DisplayRect::new(pb.x, pb.y, pb.width, pb.height),
        al.x_bounds,
        al.y_bounds,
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
    )?;
    let opts = ax.config.scene3d.unwrap_or_default();
    let dl = flatten(&content, &frame, &opts, "svg")?;

    let _ = writeln!(out, "<g clip-path=\"url(#{clip_id})\">");
    let mut hatches = HatchRegistry::new();
    paint_display_list_in_rect(out, &dl, pb, theme, HatchPattern::None, &mut hatches)?;
    out.push_str("</g>\n");
    Ok(())
}
