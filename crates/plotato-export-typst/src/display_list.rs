//! Thin Typst label collector for backend-agnostic [`plotato_core::DisplayList`] commands.
//!
//! Vector and raster commands in a `DisplayList` are rendered into the underlying SVG by
//! `plotato-export-svg` (with SVG `<text>` tags stripped); this module overlays all
//! `PaintCmd::Text` commands directly with native Typst typography.
//!
//! Callable from both 2D Cartesian axes (via [`collect_display_list_labels`]) and
//! 3D / plot-rect-only axes (via [`collect_display_list_labels_in_rect`]).

use super::helpers::{Mapper2D, TypstLabel, rotated_annotation_center};
use plotato_core::display_list::{
    DisplayList, DisplayListViewport, DisplayListVisitor, ResolvedText, walk_display_list,
};
use plotato_layout::Rect;
use std::borrow::Cow;
use std::convert::Infallible;

struct TypstLabelCollector<'a, 'out> {
    out: &'out mut Vec<TypstLabel<'a>>,
}

impl<'a> DisplayListVisitor<'a> for TypstLabelCollector<'a, '_> {
    type Error = Infallible;
    const TEXT_ONLY: bool = true;

    fn text(&mut self, t: ResolvedText<'a>) -> Result<(), Self::Error> {
        let (lx, ly) = rotated_annotation_center(t.x, t.y, t.center_y(), t.rotation_deg);
        self.out.push(TypstLabel {
            text: Cow::Borrowed(t.text),
            x: lx,
            y: ly,
            font_size: t.style.font_size_pt,
            weight: t.style.font_weight(),
            italic: t.style.italic,
            color: t.style.effective_color(),
            align: t.style.ha,
            rotation_deg: t.rotation_deg,
            is_auto_tick: false,
        });
        Ok(())
    }
}

/// Collect Typst labels from a [`DisplayList`] within a 2D Cartesian axes viewport.
pub(crate) fn collect_display_list_labels<'a>(
    dl: &'a DisplayList,
    mapper: &Mapper2D<'_>,
    out: &mut Vec<TypstLabel<'a>>,
) {
    let pb = mapper.plot_box;
    let vp = DisplayListViewport::new(pb.x, pb.y, pb.width, pb.height, |x, y| {
        mapper.map_point(x, y).map(|(px, py)| [px, py])
    });
    let mut collector = TypstLabelCollector { out };
    let Ok(()) = walk_display_list(dl, &vp, &mut collector);
}

/// Collect Typst labels from a [`DisplayList`] using only a plot rect (for 3D axes / overlays).
#[allow(dead_code)]
pub(crate) fn collect_display_list_labels_in_rect<'a>(
    dl: &'a DisplayList,
    plot_box: Rect,
    out: &mut Vec<TypstLabel<'a>>,
) {
    let vp = DisplayListViewport::plot_rect_only(
        plot_box.x,
        plot_box.y,
        plot_box.width,
        plot_box.height,
    );
    let mut collector = TypstLabelCollector { out };
    let Ok(()) = walk_display_list(dl, &vp, &mut collector);
}
