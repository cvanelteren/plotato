use gpui::{PathBuilder, canvas, div, point, prelude::*, px, rgb, rgba};

use super::FigureView;
use super::hud::HudPalette;
use crate::selection::{FastCanvasMapper2D, data_to_canvas_2d};

impl FigureView {
    pub(super) fn render_sheet_overlays(
        &self,
        scale: f64,
        img_w: f64,
        img_h: f64,
        palette: HudPalette,
    ) -> Vec<gpui::AnyElement> {
        let mut overlays: Vec<gpui::AnyElement> = Vec::new();

        // 1. Box marquee during drag
        if let Some((x0, y0, x1, y1)) = self.state.selection.draft_box_pt {
            let left = (x0.min(x1) * scale) as f32;
            let top = (y0.min(y1) * scale) as f32;
            let w = ((x1 - x0).abs() * scale).max(1.0) as f32;
            let h = ((y1 - y0).abs() * scale).max(1.0) as f32;
            overlays.push(
                div()
                    .absolute()
                    .left(px(left))
                    .top(px(top))
                    .w(px(w))
                    .h(px(h))
                    .bg(rgba(0x38BDF82E))
                    .border_1()
                    .border_color(rgb(0x0284C7))
                    .into_any_element(),
            );
        }

        // 2. Lasso freehand polyline during drag
        if self.state.selection.draft_lasso_pt.len() >= 2 {
            let pts: Vec<(f32, f32)> = self
                .state
                .selection
                .draft_lasso_pt
                .iter()
                .map(|&(x, y)| ((x * scale) as f32, (y * scale) as f32))
                .collect();
            overlays.push(
                canvas(
                    |_, _, _| {},
                    move |bounds, (), window, _cx| {
                        let ox: f32 = bounds.origin.x.into();
                        let oy: f32 = bounds.origin.y.into();
                        let mut stroke = PathBuilder::stroke(px(1.5));
                        stroke.move_to(point(px(ox + pts[0].0), px(oy + pts[0].1)));
                        for &(x, y) in &pts[1..] {
                            stroke.line_to(point(px(ox + x), px(oy + y)));
                        }
                        stroke.close();
                        if let Ok(path) = stroke.build() {
                            window.paint_path(path, rgb(0x0284C7));
                        }
                    },
                )
                .absolute()
                .size_full()
                .into_any_element(),
            );
        }

        // 3. Committed + linked selected point highlight rings (zero GPU retessellation)
        let mut cached_mapper: Option<(usize, FastCanvasMapper2D<'_>)> = None;
        for pt in self
            .state
            .selection
            .committed_points
            .iter()
            .chain(self.state.selection.linked_points.iter())
            .take(512)
        {
            let mapper = match cached_mapper {
                Some((id, m)) if id == pt.axes_id => Some(m),
                _ => self
                    .state
                    .layout
                    .axes
                    .iter()
                    .find(|a| a.axes_id == pt.axes_id)
                    .and_then(|al| {
                        self.state
                            .current_spec
                            .axes_ref(pt.axes_id)
                            .and_then(|ax| FastCanvasMapper2D::new(al, ax))
                    })
                    .inspect(|&m| {
                        cached_mapper = Some((pt.axes_id, m));
                    }),
            };
            if let Some(m) = mapper
                && let Some((cx_pt, cy_pt)) = m.map(pt.x, pt.y)
            {
                let sx = (cx_pt * scale) as f32;
                let sy = (cy_pt * scale) as f32;
                overlays.push(
                    div()
                        .absolute()
                        .left(px(sx - 4.0))
                        .top(px(sy - 4.0))
                        .w(px(8.0))
                        .h(px(8.0))
                        .rounded_full()
                        .bg(rgba(0xF59E0B55))
                        .border_1()
                        .border_color(rgb(0xD97706))
                        .into_any_element(),
                );
            }
        }

        // 4. Floating hover inspector crosshair + pill card near snapped point
        let hover_enabled = self
            .state
            .current_spec
            .interactive
            .as_ref()
            .is_none_or(|i| i.layout.hover_inspector);
        if hover_enabled
            && !self.state.selection.is_drafting()
            && let Some(hovered) = self.state.hovered_point()
            && let Some(al) = self
                .state
                .layout
                .axes
                .iter()
                .find(|a| a.axes_id == hovered.axes_id)
            && let Some(ax) = self.state.current_spec.axes_ref(hovered.axes_id)
            && let Some((cx_pt, cy_pt)) = data_to_canvas_2d(al, ax, hovered.x, hovered.y)
        {
            let pb = al.plot_box;
            let sx = (cx_pt * scale) as f32;
            let sy = (cy_pt * scale) as f32;
            let pb_left = (pb.x * scale) as f32;
            let pb_top = (pb.y * scale) as f32;
            let pb_w = (pb.width * scale).max(1.0) as f32;
            let pb_h = (pb.height * scale).max(1.0) as f32;

            // Clipped vertical + horizontal hairlines
            overlays.push(
                div()
                    .absolute()
                    .left(px(sx))
                    .top(px(pb_top))
                    .w(px(1.0))
                    .h(px(pb_h))
                    .bg(rgba(0x38BDF866))
                    .into_any_element(),
            );
            overlays.push(
                div()
                    .absolute()
                    .left(px(pb_left))
                    .top(px(sy))
                    .w(px(pb_w))
                    .h(px(1.0))
                    .bg(rgba(0x38BDF866))
                    .into_any_element(),
            );

            // Snapped marker ring + floating readout pill
            overlays.push(
                div()
                    .absolute()
                    .left(px(sx - 4.0))
                    .top(px(sy - 4.0))
                    .w(px(8.0))
                    .h(px(8.0))
                    .rounded_full()
                    .bg(rgb(palette.snap_badge_border))
                    .border_1()
                    .border_color(rgb(palette.bar_bg))
                    .into_any_element(),
            );
            let card_left = if (sx as f64) + 180.0 > img_w {
                (sx - 172.0).max(4.0)
            } else {
                sx + 10.0
            };
            let card_top = if (sy as f64) - 26.0 < 4.0 {
                (sy + 10.0).min((img_h - 24.0).max(4.0) as f32)
            } else {
                sy - 26.0
            };
            overlays.push(
                div()
                    .absolute()
                    .left(px(card_left))
                    .top(px(card_top))
                    .px_2()
                    .py(px(2.0))
                    .rounded_sm()
                    .bg(rgb(palette.snap_badge_bg))
                    .border_1()
                    .border_color(rgb(palette.snap_badge_border))
                    .text_xs()
                    .text_color(rgb(palette.snap_badge_text))
                    .child(hovered.format_readout())
                    .into_any_element(),
            );
        }

        overlays
    }
}
