//! Thin Typst label collector for backend-agnostic [`plotato_core::DisplayList`] commands.
//!
//! Vector and raster commands in a `DisplayList` are rendered into the underlying SVG by
//! `plotato-export-svg` (with SVG `<text>` tags stripped); this module overlays all
//! `PaintCmd::Text` commands directly with native Typst typography.
//!
//! Callable from both 2D Cartesian axes (via [`collect_display_list_labels`]) and
//! 3D / plot-rect-only axes (via [`collect_display_list_labels_in_rect`]).

use super::helpers::{Mapper2D, TypstLabel, rotated_annotation_center};
use plotato_core::display_list::{CoordSpace, DisplayList, PaintCmd, ordered_command_indices};
use plotato_layout::Rect;
use std::borrow::Cow;

/// Coordinate viewport for resolving [`DisplayList`] text positions in Typst points.
pub(crate) struct TypstDisplayViewport<'a> {
    pub(crate) plot_box: Rect,
    pub(crate) data_mapper: Option<&'a Mapper2D<'a>>,
}

impl<'a> TypstDisplayViewport<'a> {
    #[inline]
    pub(crate) fn cartesian(mapper: &'a Mapper2D<'a>) -> Self {
        Self {
            plot_box: mapper.plot_box,
            data_mapper: Some(mapper),
        }
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn plot_rect_only(plot_box: Rect) -> Self {
        Self {
            plot_box,
            data_mapper: None,
        }
    }

    fn map_point(&self, x: f64, y: f64, space: CoordSpace) -> Option<(f64, f64)> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        match space {
            CoordSpace::Data => self.data_mapper?.map_point(x, y),
            CoordSpace::AxesFraction => {
                let px = self.plot_box.x + x * self.plot_box.width;
                let py = self.plot_box.y + (1.0 - y) * self.plot_box.height;
                (px.is_finite() && py.is_finite()).then_some((px, py))
            }
            CoordSpace::PointsOffsetFromData { x: ax, y: ay } => {
                let (ox, oy) = self.data_mapper?.map_point(ax, ay)?;
                let px = ox + x;
                let py = oy - y;
                (px.is_finite() && py.is_finite()).then_some((px, py))
            }
        }
    }
}

/// Collect Typst labels from a [`DisplayList`] within a 2D Cartesian axes viewport.
pub(crate) fn collect_display_list_labels<'a>(
    dl: &'a DisplayList,
    mapper: &Mapper2D<'_>,
    out: &mut Vec<TypstLabel<'a>>,
) {
    let vp = TypstDisplayViewport::cartesian(mapper);
    collect_commands(&dl.commands, &vp, out);
}

/// Collect Typst labels from a [`DisplayList`] using only a plot rect (for 3D axes / overlays).
#[allow(dead_code)]
pub(crate) fn collect_display_list_labels_in_rect<'a>(
    dl: &'a DisplayList,
    plot_box: Rect,
    out: &mut Vec<TypstLabel<'a>>,
) {
    let vp = TypstDisplayViewport::plot_rect_only(plot_box);
    collect_commands(&dl.commands, &vp, out);
}

fn collect_commands<'a>(
    commands: &'a [PaintCmd],
    vp: &TypstDisplayViewport<'_>,
    out: &mut Vec<TypstLabel<'a>>,
) {
    for idx in ordered_command_indices(commands) {
        match &commands[idx] {
            PaintCmd::Text {
                x,
                y,
                text,
                style,
                space,
            } => {
                if text.is_empty() || style.effective_alpha() <= 0.0 {
                    continue;
                }
                let Some((px, py)) = vp.map_point(*x, *y, *space) else {
                    continue;
                };
                let n_lines = text.split('\n').count().max(1);
                let cy = plotato_style::valign_center_y(py, style.va, style.font_size_pt, n_lines);
                let rot = if style.rotation_deg.is_finite() {
                    style.rotation_deg
                } else {
                    0.0
                };
                let (lx, ly) = rotated_annotation_center(px, py, cy, rot);
                out.push(TypstLabel {
                    text: Cow::Borrowed(text),
                    x: lx,
                    y: ly,
                    font_size: style.font_size_pt,
                    weight: style.font_weight(),
                    italic: style.italic,
                    color: style.effective_color(),
                    align: style.ha,
                    rotation_deg: rot,
                    is_auto_tick: false,
                });
            }
            PaintCmd::Group { commands, .. } => {
                collect_commands(commands, vp, out);
            }
            _ => {}
        }
    }
}
