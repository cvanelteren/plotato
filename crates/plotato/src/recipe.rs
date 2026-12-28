//! Public extensible [`PlotRecipe`] trait for backend-agnostic custom plot types.
//!
//! Any crate can implement [`PlotRecipe`] to emit a [`DisplayList`] once and render
//! identically across SVG, PDF, Typst, direct CPU rasterization, and WGPU.

use plotato_core::SeriesSpec;
use plotato_core::display_list::DisplayList;
use plotato_style::{Color, Theme};

use crate::axes::AxesHandle;

/// Read-only axes context passed to [`PlotRecipe::emit`].
///
/// Provides the resolved figure theme, active axes ID, series index, and any
/// explicit user axis limits so recipes can style primitives consistently.
///
/// # Examples
/// ```
/// use plotato::{DisplayList, DisplayListBuilder, PlotRecipe, RecipeContext, StrokeStyle, subplots};
///
/// struct BaselineRecipe { y0: f64 }
/// impl PlotRecipe for BaselineRecipe {
///     fn emit(&self, ctx: &RecipeContext<'_>) -> DisplayList {
///         let mut b = DisplayListBuilder::new();
///         let style = StrokeStyle::solid(ctx.cycle_color(), 1.2);
///         b.polyline(vec![[0.0, self.y0], [10.0, self.y0]], style);
///         b.build()
///     }
/// }
///
/// let mut fig = subplots(1, 1);
/// fig.axes(0).add_recipe(&BaselineRecipe { y0: 1.5 });
/// ```
#[derive(Debug, Clone)]
pub struct RecipeContext<'a> {
    /// Resolved active figure theme.
    pub theme: &'a Theme,
    /// Numeric identifier of the target axes.
    pub axes_id: usize,
    /// Zero-based index of the series slot being appended on this axes.
    pub series_index: usize,
    /// Explicit user x-axis limits, if set before emitting the recipe.
    pub x_limits: Option<(f64, f64)>,
    /// Explicit user y-axis limits, if set before emitting the recipe.
    pub y_limits: Option<(f64, f64)>,
}

impl<'a> RecipeContext<'a> {
    /// Return the default cycle color for the current series slot.
    ///
    /// # Examples
    /// ```
    /// use plotato::{DisplayList, DisplayListBuilder, PlotRecipe, RecipeContext, StrokeStyle, subplots};
    ///
    /// struct SignalRecipe;
    /// impl PlotRecipe for SignalRecipe {
    ///     fn emit(&self, ctx: &RecipeContext<'_>) -> DisplayList {
    ///         let mut b = DisplayListBuilder::new();
    ///         let stroke = StrokeStyle::solid(ctx.cycle_color(), 1.5);
    ///         b.polyline(vec![[0.0, 0.4], [5.0, 1.8], [10.0, 0.9]], stroke);
    ///         b.build()
    ///     }
    /// }
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).add_recipe(&SignalRecipe);
    /// ```
    #[inline]
    pub fn cycle_color(&self) -> Color {
        self.theme.cycle.color_at(self.series_index)
    }

    /// Return a cycle color offset from the current series slot.
    ///
    /// # Arguments
    /// - `offset`: Non-negative color cycle step added to `self.series_index`.
    ///
    /// # Examples
    /// ```
    /// use plotato::{DisplayList, DisplayListBuilder, PlotRecipe, RecipeContext, StrokeStyle, subplots};
    ///
    /// struct PairedTraceRecipe;
    /// impl PlotRecipe for PairedTraceRecipe {
    ///     fn emit(&self, ctx: &RecipeContext<'_>) -> DisplayList {
    ///         let mut b = DisplayListBuilder::new();
    ///         let primary = StrokeStyle::solid(ctx.cycle_color(), 1.4);
    ///         let secondary = StrokeStyle::solid(ctx.cycle_color_offset(1), 1.4);
    ///         b.polyline(vec![[0.0, 0.2], [4.0, 1.1]], primary);
    ///         b.polyline(vec![[0.0, 0.6], [4.0, 1.5]], secondary);
    ///         b.build()
    ///     }
    /// }
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).add_recipe(&PairedTraceRecipe);
    /// ```
    #[inline]
    pub fn cycle_color_offset(&self, offset: usize) -> Color {
        self.theme.cycle.color_at(self.series_index + offset)
    }
}

/// Backend-agnostic custom plot recipe that compiles to a [`DisplayList`].
pub trait PlotRecipe {
    /// Emit all paint commands for this recipe.
    fn emit(&self, ctx: &RecipeContext<'_>) -> DisplayList;

    /// Optional legend label for this recipe.
    fn label(&self) -> Option<&str> {
        None
    }

    /// Optional legend swatch color when [`PlotRecipe::label`] is `Some`.
    fn legend_color(&self, _ctx: &RecipeContext<'_>) -> Option<Color> {
        None
    }

    /// Optional explicit drawing z-order (defaults to insertion order).
    fn zorder(&self) -> Option<i32> {
        None
    }
}

impl<'a> AxesHandle<'a> {
    /// Emit a [`PlotRecipe`] into this axes as a backend-agnostic [`DisplayList`] series.
    ///
    /// # Arguments
    /// - `recipe`: Reference to an object implementing [`PlotRecipe`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{Color, DisplayList, DisplayListBuilder, PlotRecipe, RecipeContext, StrokeStyle, subplots};
    ///
    /// struct CrosshairRecipe { x0: f64, y0: f64 }
    /// impl PlotRecipe for CrosshairRecipe {
    ///     fn emit(&self, ctx: &RecipeContext<'_>) -> DisplayList {
    ///         let mut b = DisplayListBuilder::new();
    ///         let style = StrokeStyle::solid(ctx.cycle_color(), 1.2);
    ///         b.polyline(vec![[self.x0 - 1.0, self.y0], [self.x0 + 1.0, self.y0]], style);
    ///         b.build()
    ///     }
    /// }
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).add_recipe(&CrosshairRecipe { x0: 2.5, y0: 1.4 });
    /// ```
    pub fn add_recipe(&mut self, recipe: &impl PlotRecipe) -> &mut Self {
        let theme = self.spec.effective_theme();
        let (series_index, x_limits, y_limits) = {
            let ax = self.spec();
            (ax.series.len(), ax.config.xlim, ax.config.ylim)
        };
        let ctx = RecipeContext {
            theme: &theme,
            axes_id: self.axes_id,
            series_index,
            x_limits,
            y_limits,
        };
        let display_list = recipe.emit(&ctx);
        let label = recipe.label().map(ToString::to_string);
        let legend_color = recipe.legend_color(&ctx);
        let zorder = recipe.zorder().unwrap_or(series_index as i32);
        let ax = self
            .spec
            .axes_mut(self.axes_id)
            .unwrap_or_else(|| panic!("AxesHandle references valid axes_id {}", self.axes_id));
        ax.series.push(SeriesSpec::DisplayList {
            display_list,
            label,
            legend_color,
            zorder,
        });
        self
    }

    /// Append a pre-built [`DisplayList`] directly to this axes.
    ///
    /// # Arguments
    /// - `display_list`: Validated backend-agnostic paint [`DisplayList`].
    /// - `label`: Optional legend label for this display list layer.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Color, DisplayListBuilder, StrokeStyle, subplots};
    ///
    /// let mut b = DisplayListBuilder::new();
    /// b.polyline(vec![[0.0, 0.2], [2.0, 1.4], [4.0, 0.9]], StrokeStyle::solid(Color::BLACK, 1.2));
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).add_display_list(b.build(), Some("Trajectory"));
    /// ```
    pub fn add_display_list(
        &mut self,
        display_list: DisplayList,
        label: Option<&str>,
    ) -> &mut Self {
        let ax = self
            .spec
            .axes_mut(self.axes_id)
            .unwrap_or_else(|| panic!("AxesHandle references valid axes_id {}", self.axes_id));
        ax.add_display_list(display_list, label, None);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "wgpu")]
    use crate::RenderOptions;
    use crate::{
        CoordSpace, DisplayListBuilder, DisplayRect, FillStyle, HatchPattern, Interpolation,
        LineJoin, StrokeStyle, TextStyle, subplots,
    };
    use plotato_style::{LineCap, TextAlign, TextVAlign};

    /// Multi-primitive beachball + fault polyline + holed polygon + raster + clip + text recipe.
    struct BeachballParityRecipe;

    impl PlotRecipe for BeachballParityRecipe {
        fn label(&self) -> Option<&str> {
            Some("Focal Mechanism")
        }

        fn legend_color(&self, _ctx: &RecipeContext<'_>) -> Option<Color> {
            Some(Color::from_rgba8(210, 50, 45, 255))
        }

        fn emit(&self, _ctx: &RecipeContext<'_>) -> DisplayList {
            let mut b = DisplayListBuilder::new();
            let red = Color::from_rgba8(210, 50, 45, 255);
            let navy = Color::from_rgba8(28, 62, 115, 255);
            let teal = Color::from_rgba8(24, 148, 138, 255);
            let ink = Color::from_rgba8(20, 24, 32, 255);

            // 1. AxesFraction raster backdrop (exercises 3D/satellite inset path)
            let mut frac_rgba = Vec::with_capacity(4 * 4 * 4);
            for r in 0..4u8 {
                for c in 0..4u8 {
                    frac_rgba.extend_from_slice(&[235 - r * 8, 240 - c * 6, 248, 90]);
                }
            }
            b.group(Some("backdrop"), Some(-2), true, |g| {
                g.raster_in(
                    CoordSpace::AxesFraction,
                    DisplayRect::new(0.05, 0.05, 0.25, 0.25),
                    4,
                    4,
                    frac_rgba,
                    0.85,
                    Interpolation::Nearest,
                );
            });

            // 2. Data-space raster tile
            let data_rgba = vec![
                220, 180, 60, 200, 60, 180, 220, 200, // row 0
                60, 180, 220, 200, 220, 180, 60, 200, // row 1
            ];
            b.raster(DisplayRect::new(0.5, 0.5, 1.5, 1.5), 2, 2, data_rgba);

            // 3. Polygon with interior hole and hatch
            b.polygon_with_holes(
                vec![[0.5, 5.5], [3.5, 5.5], [3.5, 8.5], [0.5, 8.5]],
                vec![vec![[1.4, 6.4], [2.6, 6.4], [2.6, 7.6], [1.4, 7.6]]],
                Some(
                    FillStyle::solid(teal)
                        .with_alpha(0.65)
                        .with_hatch(HatchPattern::Slash),
                ),
                Some(StrokeStyle::solid(ink, 1.0)),
            );

            // 4. Beachball split-circle (PointsOffsetFromData anchor at (5.0, 5.0))
            let anchor = CoordSpace::PointsOffsetFromData { x: 5.0, y: 5.0 };
            b.group(Some("beachball"), Some(5), true, |g| {
                g.circle_in(
                    anchor,
                    0.0,
                    0.0,
                    22.0,
                    Some(FillStyle::solid(Color::WHITE)),
                    Some(StrokeStyle::solid(ink, 1.4)),
                )
                .wedge_in(
                    anchor,
                    0.0,
                    0.0,
                    22.0,
                    0.0,
                    0.0,
                    90.0,
                    Some(FillStyle::solid(red)),
                    None,
                )
                .wedge_in(
                    anchor,
                    0.0,
                    0.0,
                    22.0,
                    0.0,
                    180.0,
                    270.0,
                    Some(FillStyle::solid(red)),
                    None,
                )
                .arc_in(
                    anchor,
                    0.0,
                    0.0,
                    28.0,
                    -35.0,
                    35.0,
                    StrokeStyle::solid(navy, 1.2)
                        .with_cap(LineCap::Round)
                        .with_join(LineJoin::Round),
                )
                .text_in(
                    anchor,
                    0.0,
                    30.0,
                    "Mw 6.8",
                    TextStyle::new(8.5, ink)
                        .with_bold(true)
                        .with_align(TextAlign::Center, TextVAlign::Bottom),
                );
            });

            // 5. Dashed polyline with NaN pen-up break
            b.polyline(
                vec![
                    [1.0, 2.5],
                    [4.0, 4.0],
                    [f64::NAN, f64::NAN],
                    [6.0, 6.0],
                    [9.0, 7.5],
                ],
                StrokeStyle::solid(navy, 1.6)
                    .with_dashes(vec![5.0, 3.0])
                    .with_cap(LineCap::Butt),
            );

            // 6. Clipped rect + AxesFraction label
            b.push_clip(DisplayRect::new(6.5, 1.0, 2.5, 2.5))
                .rect(
                    6.0,
                    0.5,
                    3.5,
                    3.5,
                    Some(FillStyle::solid(red).with_alpha(0.45)),
                    Some(StrokeStyle::solid(ink, 0.9)),
                )
                .pop_clip()
                .text_in(
                    CoordSpace::AxesFraction,
                    0.96,
                    0.94,
                    "Recipe Parity",
                    TextStyle::new(8.0, ink)
                        .with_italic(true)
                        .with_align(TextAlign::Right, TextVAlign::Top),
                );

            b.bounds_override([0.0, 10.0], [0.0, 10.0]);
            b.build()
        }
    }

    #[test]
    fn recipe_renders_across_all_five_backends_with_parity() {
        let mut fig = subplots(1, 1);
        fig.axes(0)
            .add_recipe(&BeachballParityRecipe)
            .title("DisplayList Parity")
            .xlabel("X")
            .ylabel("Y");

        // JSON round-trip preserves exact rendering
        let json = fig.to_json().expect("serialize figure with DisplayList");
        let rt_fig = crate::Figure::from_json(&json).expect("deserialize DisplayList figure");

        // 1. SVG backend
        let svg = fig.to_svg().expect("svg render failed");
        let rt_svg = rt_fig.to_svg().expect("round-trip svg render failed");
        assert_eq!(svg, rt_svg, "JSON round-trip altered DisplayList SVG");
        assert!(svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>"));
        assert!(svg.contains("<circle "), "expected beachball circle in SVG");
        assert!(svg.contains("<image "), "expected raster image in SVG");
        assert!(
            svg.contains("dl-clip-"),
            "expected PushClip clipPath in SVG"
        );
        assert!(
            svg.contains("data-dl-group=\"beachball\""),
            "expected named group in SVG"
        );
        assert!(svg.contains("Mw 6.8"), "expected recipe text in SVG");
        assert!(
            svg.contains("Recipe Parity"),
            "expected AxesFraction text in SVG"
        );

        // 2. PDF backend
        let pdf = fig.to_pdf().expect("pdf render failed");
        assert!(pdf.starts_with(b"%PDF-"), "invalid PDF header");
        assert!(pdf.len() > 1_000, "unexpectedly small PDF: {}", pdf.len());

        // 3. Typst backend
        let typst = fig.to_typst().expect("typst render failed");
        assert!(typst.contains("Mw 6.8"), "expected recipe text in Typst");
        assert!(
            typst.contains("Recipe Parity"),
            "expected AxesFraction text in Typst"
        );

        // 4. Direct CPU rasterizer (must NOT fall back to SVG!)
        let layout = plotato_layout::solve_layout(fig.spec()).expect("layout failed");
        assert!(
            plotato_render_wgpu::can_render_direct_cpu(fig.spec(), &layout),
            "DisplayList figure must be eligible for cpu_direct"
        );
        let dpi = 120.0;
        let direct_img = plotato_render_wgpu::render_rgba_cpu_direct(fig.spec(), &layout, dpi)
            .expect("cpu_direct render failed");
        let svg_img = plotato_render_wgpu::render_rgba_cpu_svg_fallback(fig.spec(), &layout, dpi)
            .expect("svg fallback render failed");
        assert_eq!(direct_img.width, svg_img.width);
        assert_eq!(direct_img.height, svg_img.height);
        assert!(direct_img.width > 100 && direct_img.height > 100);

        // Verify non-blank painted pixels and high pixel parity between cpu_direct and SVG+resvg
        let total_px = (direct_img.width * direct_img.height) as usize;
        let mut colored_direct = 0usize;
        let mut diff_sum: u64 = 0;
        for (a, b) in direct_img
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(svg_img.pixels.as_chunks::<4>().0.iter())
        {
            if a[0] < 245 || a[1] < 245 || a[2] < 245 {
                colored_direct += 1;
            }
            diff_sum += (a[0].abs_diff(b[0]) as u64)
                + (a[1].abs_diff(b[1]) as u64)
                + (a[2].abs_diff(b[2]) as u64);
        }
        assert!(
            colored_direct > total_px / 50,
            "cpu_direct image appears blank ({colored_direct}/{total_px} non-white pixels)"
        );
        let mean_channel_diff = (diff_sum as f64) / ((total_px * 3) as f64);
        assert!(
            mean_channel_diff < 12.0,
            "cpu_direct vs SVG mean channel diff too high: {mean_channel_diff:.2}"
        );

        // 5. WGPU tessellator + GPU render (when compiled with --features wgpu)
        #[cfg(feature = "wgpu")]
        {
            let opts = RenderOptions {
                dpi,
                ..RenderOptions::default()
            };
            let scene =
                plotato_render_wgpu::SceneCache::build_with_options(fig.spec(), &layout, &opts)
                    .expect("wgpu scene tessellation failed");
            assert!(
                !scene.vertices_2d.is_empty() && !scene.indices_2d.is_empty(),
                "expected tessellated 2D geometry for DisplayList"
            );
            assert!(
                scene
                    .items
                    .iter()
                    .any(|it| matches!(it, plotato_render_wgpu::SceneItem::BatchImage(_))),
                "expected BatchImage for DisplayList Raster commands"
            );
            assert!(
                scene.labels.iter().any(|l| l.text == "Mw 6.8"),
                "expected DisplayList text label in WGPU scene"
            );
            if let Ok(gpu_img) = scene.render_rgba(dpi) {
                assert_eq!(gpu_img.width, direct_img.width);
                assert_eq!(gpu_img.height, direct_img.height);
                let mut gpu_colored = 0usize;
                for px in gpu_img.pixels.as_chunks::<4>().0 {
                    if px[0] < 245 || px[1] < 245 || px[2] < 245 {
                        gpu_colored += 1;
                    }
                }
                assert!(
                    gpu_colored > total_px / 50,
                    "WGPU image appears blank ({gpu_colored}/{total_px})"
                );
            }
        }
    }

    #[test]
    fn axes_fraction_full_raster_renders_across_all_backends() {
        let mut dl_b = DisplayListBuilder::new();
        let mut rgba = Vec::with_capacity(8 * 8 * 4);
        for r in 0..8u8 {
            for c in 0..8u8 {
                rgba.extend_from_slice(&[30 + c * 28, 40 + r * 26, 200, 255]);
            }
        }
        dl_b.raster_in(
            CoordSpace::AxesFraction,
            DisplayRect::unit(),
            8,
            8,
            rgba,
            1.0,
            Interpolation::Bilinear,
        );
        let dl = dl_b.build();
        dl.validate()
            .expect("valid AxesFraction raster display list");

        let mut fig = subplots(1, 1);
        fig.axes(0)
            .add_display_list(dl, Some("3D Inset"))
            .xlim(0.0, 1.0)
            .ylim(0.0, 1.0);

        let svg = fig.to_svg().expect("svg");
        assert!(svg.contains("<image "), "expected raster in SVG");
        let pdf = fig.to_pdf().expect("pdf");
        assert!(pdf.starts_with(b"%PDF-"));
        let typst = fig.to_typst().expect("typst");
        assert!(typst.contains("image(") || typst.contains("#image"));

        let layout = plotato_layout::solve_layout(fig.spec()).expect("layout");
        assert!(plotato_render_wgpu::can_render_direct_cpu(
            fig.spec(),
            &layout
        ));
        let direct_img =
            plotato_render_wgpu::render_rgba_cpu_direct(fig.spec(), &layout, 100.0).expect("cpu");
        let svg_img = plotato_render_wgpu::render_rgba_cpu_svg_fallback(fig.spec(), &layout, 100.0)
            .expect("svg_fallback");
        assert_eq!(direct_img.width, svg_img.width);
        assert_eq!(direct_img.height, svg_img.height);
        let total_px = (direct_img.width * direct_img.height) as usize;
        let diff_sum: u64 = direct_img
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(svg_img.pixels.as_chunks::<4>().0.iter())
            .map(|(a, b)| {
                (a[0].abs_diff(b[0]) as u64)
                    + (a[1].abs_diff(b[1]) as u64)
                    + (a[2].abs_diff(b[2]) as u64)
            })
            .sum();
        let mean_diff = (diff_sum as f64) / ((total_px * 3) as f64);
        assert!(
            mean_diff < 10.0,
            "AxesFraction raster cpu_direct vs SVG mean diff too high: {mean_diff:.2}"
        );

        #[cfg(feature = "wgpu")]
        {
            let opts = RenderOptions {
                dpi: 100.0,
                ..RenderOptions::default()
            };
            let scene =
                plotato_render_wgpu::SceneCache::build_with_options(fig.spec(), &layout, &opts)
                    .expect("wgpu scene");
            assert!(
                scene
                    .items
                    .iter()
                    .any(|it| matches!(it, plotato_render_wgpu::SceneItem::BatchImage(_))),
                "expected BatchImage for AxesFraction Raster"
            );
        }
    }
}
