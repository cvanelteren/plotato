use std::sync::{Arc, RwLock};

use plotato_core::{FigureSpec, TextMode};
use plotato_layout::{LayoutError, LayoutResult, solve_layout_with_text_mode};

#[inline]
pub(super) fn native_fallback_text_mode(mode: TextMode) -> TextMode {
    match mode {
        TextMode::Typst => TextMode::Plain,
        other => other,
    }
}

#[derive(Default)]
struct LayoutCacheSlots {
    native: Option<Arc<LayoutResult>>,
    raw_typst: Option<Arc<LayoutResult>>,
    #[cfg(test)]
    solves: u64,
}

/// Thread-safe interior-mutable cache for solved [`LayoutResult`] instances on [`super::Figure`].
///
/// Most backends share the native-fallback text mode (`Typst -> Plain`), while native Typst
/// and HTML exports solve with the raw `spec.text_mode`. When `spec.text_mode != TextMode::Typst`,
/// both paths share a single cached `Arc<LayoutResult>`.
pub(super) struct LayoutCache {
    slots: RwLock<LayoutCacheSlots>,
}

impl Default for LayoutCache {
    fn default() -> Self {
        Self::new()
    }
}

impl LayoutCache {
    #[inline]
    pub(super) fn new() -> Self {
        Self {
            slots: RwLock::new(LayoutCacheSlots::default()),
        }
    }

    /// Clear all cached layouts without acquiring any atomic lock (requires `&mut self`).
    #[inline]
    pub(super) fn invalidate(&mut self) {
        if let Ok(slots) = self.slots.get_mut() {
            slots.native = None;
            slots.raw_typst = None;
        } else if let Ok(mut slots) = self.slots.write() {
            slots.native = None;
            slots.raw_typst = None;
        }
    }

    /// Clone cached `Arc<LayoutResult>` handles in O(1) without copying layout geometry.
    pub(super) fn clone_cache(&self) -> Self {
        let (native, raw_typst) = if let Ok(guard) = self.slots.read() {
            (guard.native.clone(), guard.raw_typst.clone())
        } else {
            (None, None)
        };
        Self {
            slots: RwLock::new(LayoutCacheSlots {
                native,
                raw_typst,
                #[cfg(test)]
                solves: 0,
            }),
        }
    }

    /// Retrieve or solve the layout for `spec`, using `native_fallback_text_mode` when
    /// `use_native_fallback` is `true` and raw `spec.text_mode` otherwise.
    pub(super) fn get_or_solve(
        &self,
        spec: &FigureSpec,
        use_native_fallback: bool,
    ) -> Result<Arc<LayoutResult>, LayoutError> {
        let use_raw_typst_slot = !use_native_fallback && spec.text_mode == TextMode::Typst;
        if let Ok(guard) = self.slots.read() {
            let hit = if use_raw_typst_slot {
                guard.raw_typst.as_ref()
            } else {
                guard.native.as_ref()
            };
            if let Some(layout) = hit {
                return Ok(Arc::clone(layout));
            }
        }

        let eff_mode = if use_native_fallback {
            native_fallback_text_mode(spec.text_mode)
        } else {
            spec.text_mode
        };
        let solved = Arc::new(solve_layout_with_text_mode(spec, eff_mode)?);

        if let Ok(mut guard) = self.slots.write() {
            if use_raw_typst_slot {
                guard.raw_typst = Some(Arc::clone(&solved));
            } else {
                guard.native = Some(Arc::clone(&solved));
            }
            #[cfg(test)]
            {
                guard.solves = guard.solves.wrapping_add(1);
            }
        }
        Ok(solved)
    }

    #[cfg(test)]
    pub(super) fn solve_count(&self) -> u64 {
        self.slots.read().map_or(0, |g| g.solves)
    }

    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.slots
            .read()
            .map_or(true, |g| g.native.is_none() && g.raw_typst.is_none())
    }
}

impl super::Figure {
    /// Return the solved figure layout, reusing the cached solve while the spec is unchanged.
    ///
    /// The layout uses the native-fallback text mode shared by the SVG, PDF, and raster
    /// backends, so repeated QA or render calls on an unmodified figure skip re-solving.
    ///
    /// # Errors
    /// Returns [`PlotatoError`](crate::PlotatoError) when the layout solver rejects the spec.
    pub fn cached_layout(&self) -> Result<Arc<LayoutResult>, crate::error::PlotatoError> {
        self.layout_for_native()
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;

    const _: fn() = || {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Figure>();
    };

    #[test]
    fn multi_export_reuses_single_layout_solve() {
        let mut fig = subplots(1, 2);
        fig.suptitle("Multi-Backend Cache Test");
        fig.axes(0)
            .plot([0.0, 1.0, 2.0], [0.5, 1.5, 1.0], Some("A"));
        fig.axes(1)
            .plot([0.0, 1.0, 2.0], [1.0, 0.2, 0.9], Some("B"));

        assert_eq!(fig.layout_cache.solve_count(), 0);
        let svg1 = fig.to_svg().expect("svg1");
        assert_eq!(fig.layout_cache.solve_count(), 1);
        let pdf = fig.to_pdf().expect("pdf");
        assert!(pdf.starts_with(b"%PDF-"));
        assert_eq!(fig.layout_cache.solve_count(), 1);
        let typ = fig.to_typst().expect("typst");
        assert!(!typ.is_empty());
        assert_eq!(fig.layout_cache.solve_count(), 1);
        let png = fig.to_png_cpu(72.0).expect("png");
        assert!(png.starts_with(b"\x89PNG"));
        assert_eq!(fig.layout_cache.solve_count(), 1);
        let html = fig.to_html().expect("html");
        assert!(html.contains("<svg"));
        assert_eq!(fig.layout_cache.solve_count(), 1);
        let svg2 = fig.to_svg().expect("svg2");
        assert_eq!(svg1, svg2);
        assert_eq!(fig.layout_cache.solve_count(), 1);
    }

    #[test]
    fn mutations_always_invalidate_layout_cache() {
        let mut fig = subplots(1, 2);
        fig.axes(0).plot([0.0, 1.0], [0.0, 1.0], Some("s"));

        // Populate cache
        let _ = fig.to_svg().expect("svg");
        assert!(!fig.layout_cache.is_empty());
        assert_eq!(fig.layout_cache.solve_count(), 1);

        // 1. suptitle mutation
        fig.suptitle("Updated Title");
        assert!(fig.layout_cache.is_empty());
        let svg = fig.to_svg().expect("svg after suptitle");
        assert!(svg.contains("Updated Title"));
        assert_eq!(fig.layout_cache.solve_count(), 2);

        // 2. axes() mutation
        fig.axes(0).title("Panel Zero");
        assert!(fig.layout_cache.is_empty());
        let svg = fig.to_svg().expect("svg after axes");
        assert!(svg.contains("Panel Zero"));
        assert_eq!(fig.layout_cache.solve_count(), 3);

        // 3. spec_mut() mutation
        fig.spec_mut().dpi = 144.0;
        assert!(fig.layout_cache.is_empty());
        let _ = fig.to_svg().expect("svg after spec_mut");
        assert_eq!(fig.layout_cache.solve_count(), 4);

        // 4. IndexMut mutation
        fig[1].config.title = Some("Indexed Panel".to_string());
        assert!(fig.layout_cache.is_empty());
        let svg = fig.to_svg().expect("svg after index_mut");
        assert!(svg.contains("Indexed Panel"));
        assert_eq!(fig.layout_cache.solve_count(), 5);

        // 5. apply_patch mutation
        fig.apply_patch(r#"[{"op":"replace","path":"/suptitle","value":"Patched Suptitle"}]"#)
            .expect("patch");
        assert!(fig.layout_cache.is_empty());
        let svg = fig.to_svg().expect("svg after patch");
        assert!(svg.contains("Patched Suptitle"));
        assert_eq!(fig.layout_cache.solve_count(), 6);

        // 6. all_axes() mutation
        fig.all_axes().grid(true);
        assert!(fig.layout_cache.is_empty());
        let _ = fig.to_svg().expect("svg after all_axes");
        assert_eq!(fig.layout_cache.solve_count(), 7);

        // 7. Clone preserves equality & isolation
        let mut cloned = fig.clone();
        assert_eq!(fig, cloned);
        cloned.suptitle("Diverged");
        assert_ne!(fig, cloned);
        assert!(!fig.layout_cache.is_empty());
        assert!(cloned.layout_cache.is_empty());
    }

    #[test]
    fn typst_text_mode_uses_separate_cache_slot_and_matches_uncached() {
        let mut fig = subplots(1, 1);
        fig.text_mode(TextMode::Typst).suptitle("$alpha + beta$");
        fig.axes(0).plot([0.0, 1.0, 2.0], [1.0, 2.0, 1.5], None);

        let svg_cached = fig.to_svg().expect("svg");
        let typ_cached = fig.to_typst().expect("typst");
        assert_eq!(fig.layout_cache.solve_count(), 2);

        let svg_direct = plotato_export_svg::render_svg(fig.spec()).expect("direct svg");
        let typ_direct = plotato_export_typst::render_typst(fig.spec()).expect("direct typst");
        assert_eq!(svg_cached, svg_direct);
        assert_eq!(typ_cached, typ_direct);
    }
}
