//! Color- and stroke-bucketed vector path batchers for high-density PDF primitives.

use super::super::prelude::*;
use super::{make_fill, make_stroke};

/// Color-bucketed vector path batcher for high-density PDF primitives (scatter, quadmesh, contours).
/// Groups identically colored shapes into a single `krilla::Path` to collapse tens of thousands of
/// PDF draw calls and graphics-state transitions into at most ~256 calls without losing vector fidelity.
pub(in super::super) struct ColorPathBatcher {
    index: std::collections::HashMap<[u8; 4], usize>,
    buckets: Vec<(Color, PathBuilder)>,
}

impl ColorPathBatcher {
    pub(in super::super) fn with_capacity(cap: usize) -> Self {
        Self {
            index: std::collections::HashMap::with_capacity(cap),
            buckets: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub(in super::super) fn bucket_mut(&mut self, color: Color) -> &mut PathBuilder {
        let key = color.to_rgba8();
        let idx = *self.index.entry(key).or_insert_with(|| {
            let idx = self.buckets.len();
            self.buckets.push((color, PathBuilder::new()));
            idx
        });
        &mut self.buckets[idx].1
    }

    pub(in super::super) fn flush_fill_stroke(
        self,
        surface: &mut Surface<'_>,
        edge: Option<(Color, f64)>,
        seam_stroke_width: Option<f64>,
    ) {
        let fixed_stroke =
            edge.and_then(|(ec, ew)| make_stroke(ec, ew, &[], LineCap::Round, LineJoin::Round));
        for (color, pb) in self.buckets {
            if let Some(path) = pb.finish() {
                let f = (color.a > 0.0).then(|| make_fill(color));
                let s = if let Some(sw) = seam_stroke_width {
                    make_stroke(color, sw, &[], LineCap::Round, LineJoin::Round)
                } else {
                    fixed_stroke.clone()
                };
                if f.is_none() && s.is_none() {
                    continue;
                }
                surface.set_fill(f);
                surface.set_stroke(s);
                surface.draw_path(&path);
            }
        }
    }
}

/// Groups stroke-only paths by `(color, quantized_width)` so mixed-size scatter markers
/// (e.g. `s=[36, 1600]` with `HLine`/`VLine`) each stroke with their own width while
/// uniform-size series still collapse into a single PDF draw call per color.
pub(in super::super) struct StrokePathBatcher {
    index: std::collections::HashMap<([u8; 4], u32), usize>,
    buckets: Vec<(Color, f64, PathBuilder)>,
}

impl StrokePathBatcher {
    pub(in super::super) fn with_capacity(cap: usize) -> Self {
        Self {
            index: std::collections::HashMap::with_capacity(cap),
            buckets: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub(in super::super) fn bucket_mut(&mut self, color: Color, width: f64) -> &mut PathBuilder {
        let w_q = (width.max(0.0) * 100.0).round() as u32;
        let key = (color.to_rgba8(), w_q);
        let idx = *self.index.entry(key).or_insert_with(|| {
            let idx = self.buckets.len();
            self.buckets
                .push((color, (w_q as f64) * 0.01, PathBuilder::new()));
            idx
        });
        &mut self.buckets[idx].2
    }

    pub(in super::super) fn flush_stroke_cap(self, surface: &mut Surface<'_>, cap: LineCap) {
        for (color, width, pb) in self.buckets {
            if let Some(path) = pb.finish()
                && let Some(s) = make_stroke(color, width, &[], cap, LineJoin::Round)
            {
                surface.set_fill(None);
                surface.set_stroke(Some(s));
                surface.draw_path(&path);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_and_stroke_path_batchers_preserve_first_seen_order_and_quantization() {
        let c1 = Color::rgba(0.1, 0.2, 0.3, 1.0);
        let c2 = Color::rgba(0.8, 0.2, 0.1, 1.0);
        let c3 = Color::rgba(0.2, 0.7, 0.4, 0.5);

        let mut cbatch = ColorPathBatcher::with_capacity(4);
        cbatch.bucket_mut(c1).move_to(0.0, 0.0);
        cbatch.bucket_mut(c2).move_to(1.0, 1.0);
        cbatch.bucket_mut(c1).line_to(2.0, 2.0);
        cbatch.bucket_mut(c3).move_to(3.0, 3.0);
        assert_eq!(cbatch.buckets.len(), 3);
        assert_eq!(cbatch.buckets[0].0.to_rgba8(), c1.to_rgba8());
        assert_eq!(cbatch.buckets[1].0.to_rgba8(), c2.to_rgba8());
        assert_eq!(cbatch.buckets[2].0.to_rgba8(), c3.to_rgba8());

        let mut sbatch = StrokePathBatcher::with_capacity(4);
        sbatch.bucket_mut(c1, 1.254).move_to(0.0, 0.0);
        sbatch.bucket_mut(c2, 2.5).move_to(1.0, 1.0);
        // Same quantized width (1.25) reuses first bucket without changing order.
        sbatch.bucket_mut(c1, 1.249).line_to(2.0, 2.0);
        // Different quantized width creates a new bucket at the end.
        sbatch.bucket_mut(c1, 1.26).move_to(3.0, 3.0);
        assert_eq!(sbatch.buckets.len(), 3);
        assert_eq!(sbatch.buckets[0].0.to_rgba8(), c1.to_rgba8());
        assert!((sbatch.buckets[0].1 - 1.25).abs() < 1e-12);
        assert_eq!(sbatch.buckets[1].0.to_rgba8(), c2.to_rgba8());
        assert!((sbatch.buckets[1].1 - 2.50).abs() < 1e-12);
        assert_eq!(sbatch.buckets[2].0.to_rgba8(), c1.to_rgba8());
        assert!((sbatch.buckets[2].1 - 1.26).abs() < 1e-12);
    }
}
