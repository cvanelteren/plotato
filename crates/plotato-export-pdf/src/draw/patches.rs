//! 2D PatchSpec rendering, series/patch z-order interleaving, and WCS overlays.

use super::axes_2d::*;
use super::prelude::*;
use super::primitives::*;
use super::series_2d::*;

// ---------------------------------------------------------------------------
// PatchSpec Rendering (all 8 variants)
// ---------------------------------------------------------------------------

#[inline]
fn set_pdf_clip(
    surface: &mut Surface<'_>,
    clipped: &mut bool,
    clip_path: Option<&Path>,
    want: bool,
) {
    if *clipped == want {
        return;
    }
    if want {
        if let Some(path) = clip_path {
            surface.push_clip_path(path, &FillRule::NonZero);
            *clipped = true;
        }
    } else {
        surface.pop();
        *clipped = false;
    }
}

pub(super) fn render_interleaved_series_and_patches_2d_with_grid<F>(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    fonts: &FontPack,
    mut mid_grid: Option<F>,
) -> Result<(), PdfError>
where
    F: FnMut(&mut Surface<'_>),
{
    let clip_path = krect(mapper.plot_box).and_then(|kr| {
        let mut pb = PathBuilder::new();
        pb.push_rect(kr);
        pb.finish()
    });
    let mut clipped = false;
    let max_bg_raster_z = ax
        .series
        .iter()
        .filter(|s| plotato_core::marks::is_bg_raster_series(s) && series_zorder(s) <= 1)
        .map(series_zorder)
        .max();

    let result: Result<(), PdfError> = (|| {
        if max_bg_raster_z.is_some() {
            let span_refs: Vec<PatchSpec> = ax
                .patches
                .iter()
                .filter(|p| {
                    matches!(
                        p,
                        PatchSpec::HSpan { zorder: None, .. }
                            | PatchSpec::VSpan { zorder: None, .. }
                    )
                })
                .cloned()
                .collect();
            if !span_refs.is_empty() {
                set_pdf_clip(surface, &mut clipped, clip_path.as_ref(), true);
                render_patches_2d(surface, &span_refs, mapper, ax.config.hatch, theme, fonts)?;
            }
        } else if !ax.patches.is_empty() {
            set_pdf_clip(surface, &mut clipped, clip_path.as_ref(), true);
            render_reference_patches_2d(
                surface,
                &ax.patches,
                mapper,
                ax.config.hatch,
                theme,
                fonts,
            )?;
        }

        let mut items: Vec<(i32, u8, usize)> =
            Vec::with_capacity(ax.series.len() + ax.patches.len() + 1);
        for (i, s) in ax.series.iter().enumerate() {
            items.push((series_zorder(s), 1, i));
        }
        for (j, p) in ax.patches.iter().enumerate() {
            if let Some(z) = p.zorder() {
                let kind = if p.is_reference() { 0 } else { 3 };
                items.push((z, kind, j));
            } else if let Some(bg_z) = max_bg_raster_z
                && matches!(p, PatchSpec::HLine { .. } | PatchSpec::VLine { .. })
            {
                items.push((bg_z, 2, j));
            }
        }
        if mid_grid.is_some() {
            items.push((1, 4, 0));
        }
        items.sort_by_key(|&(z, kind, _)| (z, kind));
        for (_, kind, idx) in items {
            if kind == 1 {
                let want_clip = !ax.series[idx].is_unclipped_display_list();
                set_pdf_clip(surface, &mut clipped, clip_path.as_ref(), want_clip);
                render_series_2d(
                    surface,
                    spec,
                    &ax.series[idx],
                    mapper,
                    &SeriesRenderCtx {
                        color_norm: &ax.config.color_norm,
                        axes_hatch: ax.config.hatch,
                        theme,
                        fonts,
                    },
                )?;
            } else if kind == 4 {
                set_pdf_clip(surface, &mut clipped, clip_path.as_ref(), true);
                if let Some(ref mut f) = mid_grid {
                    f(surface);
                }
            } else {
                set_pdf_clip(surface, &mut clipped, clip_path.as_ref(), true);
                render_patches_2d(
                    surface,
                    std::slice::from_ref(&ax.patches[idx]),
                    mapper,
                    ax.config.hatch,
                    theme,
                    fonts,
                )?;
            }
        }

        if ax
            .patches
            .iter()
            .any(|p| p.zorder().is_none() && !p.is_reference())
        {
            set_pdf_clip(surface, &mut clipped, clip_path.as_ref(), true);
            render_shape_patches_2d(surface, &ax.patches, mapper, ax.config.hatch, theme, fonts)?;
        }
        Ok(())
    })();

    set_pdf_clip(surface, &mut clipped, clip_path.as_ref(), false);
    result
}

pub(super) fn render_interleaved_series_and_patches_2d(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    render_interleaved_series_and_patches_2d_with_grid(
        surface,
        spec,
        ax,
        mapper,
        theme,
        fonts,
        None::<fn(&mut Surface<'_>)>,
    )
}

pub(super) fn render_reference_patches_2d(
    surface: &mut Surface<'_>,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    axes_hatch: HatchPattern,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let refs: Vec<PatchSpec> = patches
        .iter()
        .filter(|p| {
            matches!(
                p,
                PatchSpec::HSpan { zorder: None, .. }
                    | PatchSpec::VSpan { zorder: None, .. }
                    | PatchSpec::HLine { zorder: None, .. }
                    | PatchSpec::VLine { zorder: None, .. }
            )
        })
        .cloned()
        .collect();
    if refs.is_empty() {
        return Ok(());
    }
    render_patches_2d(surface, &refs, mapper, axes_hatch, theme, fonts)
}

pub(super) fn render_shape_patches_2d(
    surface: &mut Surface<'_>,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    axes_hatch: HatchPattern,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let shape_only: Vec<&PatchSpec> = patches
        .iter()
        .filter(|p| p.zorder().is_none() && !p.is_reference())
        .collect();
    if shape_only.is_empty() {
        return Ok(());
    }
    let cloned: Vec<PatchSpec> = shape_only.into_iter().cloned().collect();
    render_patches_2d(surface, &cloned, mapper, axes_hatch, theme, fonts)
}

pub(super) fn render_patches_2d(
    surface: &mut Surface<'_>,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    axes_hatch: HatchPattern,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let mut sink = PdfSink::new(surface, mapper, theme, fonts);
    for patch in patches {
        plotato_core::marks::try_lower_patch(patch, axes_hatch, theme, &mut sink);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// WCS Overlays, Beam & Scalebar Rendering
// ---------------------------------------------------------------------------

pub(super) fn render_wcs_overlays(
    surface: &mut Surface<'_>,
    ax: &AxesSpec,
    ax_layout: &AxesLayout,
    wcs: &WcsSpec,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    fonts: &FontPack,
) {
    let pb = mapper.plot_box;
    let has_img = ax
        .series
        .iter()
        .any(plotato_core::marks::is_wcs_raster_series);

    // 1. Primary celestial coordinate grid
    if wcs.show_grid && wcs.grid_alpha > 0.0 {
        let ls = LineStyle::from_str_spec(&wcs.grid_linestyle).unwrap_or(LineStyle::Dashed);
        if ls != LineStyle::None {
            let base_col = wcs
                .grid_color_hex
                .as_deref()
                .and_then(|h| Color::from_hex(h).ok())
                .unwrap_or(if has_img {
                    Color::WHITE
                } else {
                    theme.grid_color
                });
            let gcol = base_col.with_alpha((base_col.a * wcs.grid_alpha).clamp(0.0, 1.0));
            let glw = if wcs.grid_linewidth.is_finite() && wcs.grid_linewidth > 0.0 {
                wcs.grid_linewidth
            } else {
                theme.grid_linewidth.max(0.55)
            };
            let gdash = ls.dash_array(glw);
            let wcs_grid = plotato_geo::compute_wcs_grid(
                wcs,
                ax_layout.x_bounds,
                ax_layout.y_bounds,
                ax.config.invert_x,
                ax.config.invert_y,
                5,
            );
            for line in &wcs_grid.grid_polylines {
                let mut pts = Vec::with_capacity(line.len());
                for &(px, py) in line {
                    if let Some(mp) = mapper.map_point(px, py) {
                        pts.push(mp);
                    }
                }
                if pts.len() >= 2 {
                    stroke_polyline(surface, &pts, gcol, glw, &gdash, false);
                }
            }
        }
    }

    // 2. Secondary celestial coordinate frame overlays
    for overlay in &wcs.overlays {
        if !overlay.show_grid || overlay.grid_alpha <= 0.0 {
            continue;
        }
        let ls = LineStyle::from_str_spec(&overlay.grid_linestyle).unwrap_or(LineStyle::Dotted);
        if ls == LineStyle::None {
            continue;
        }
        let base_col = overlay
            .grid_color_hex
            .as_deref()
            .and_then(|h| Color::from_hex(h).ok())
            .unwrap_or_else(|| {
                if has_img {
                    Color::from_rgba8(0xFF, 0xD1, 0x66, 255)
                } else {
                    Color::from_rgba8(0xC8, 0x5A, 0x32, 255)
                }
            });
        let ocol = base_col.with_alpha((base_col.a * overlay.grid_alpha).clamp(0.0, 1.0));
        let olw = if overlay.grid_linewidth.is_finite() && overlay.grid_linewidth > 0.0 {
            overlay.grid_linewidth
        } else {
            0.6
        };
        let odash = ls.dash_array(olw);
        let og = plotato_geo::compute_wcs_overlay_grid(
            wcs,
            overlay,
            ax_layout.x_bounds,
            ax_layout.y_bounds,
            ax.config.invert_x,
            ax.config.invert_y,
            4,
        );
        for line in &og.grid_polylines {
            let mut pts = Vec::with_capacity(line.len());
            for &(px, py) in line {
                if let Some(mp) = mapper.map_point(px, py) {
                    pts.push(mp);
                }
            }
            if pts.len() >= 2 {
                stroke_polyline(surface, &pts, ocol, olw, &odash, false);
            }
        }
    }

    let cx_px = 0.5 * (ax_layout.x_bounds.0 + ax_layout.x_bounds.1);
    let cy_px = 0.5 * (ax_layout.y_bounds.0 + ax_layout.y_bounds.1);
    let x_span_px = (ax_layout.x_bounds.1 - ax_layout.x_bounds.0)
        .abs()
        .max(1e-12);
    let y_span_px = (ax_layout.y_bounds.1 - ax_layout.y_bounds.0)
        .abs()
        .max(1e-12);
    let pt_per_px_x = pb.width / x_span_px;
    let pt_per_px_y = pb.height / y_span_px;
    let pt_per_px = 0.5 * (pt_per_px_x + pt_per_px_y);

    // 3. Telescope synthesized beam ellipse
    if let Some(ref beam) = wcs.beam
        && beam.major_deg.is_finite()
        && beam.minor_deg.is_finite()
        && beam.major_deg > 0.0
        && beam.minor_deg > 0.0
    {
        let (deg_per_px, (nx_px, ny_px)) = wcs.local_scale_and_north(cx_px, cy_px);
        let det = wcs.cd[0][0] * wcs.cd[1][1] - wcs.cd[0][1] * wcs.cd[1][0];
        let (ex_px, ey_px) = if det < 0.0 {
            (-ny_px, nx_px)
        } else {
            (ny_px, -nx_px)
        };

        let (ncx, ncy) = if let (Some(p0), Some(pn)) = (
            mapper.map_point(cx_px, cy_px),
            mapper.map_point(cx_px + nx_px, cy_px + ny_px),
        ) {
            let dx = pn[0] - p0[0];
            let dy = pn[1] - p0[1];
            let len = dx.hypot(dy).max(1e-12);
            (dx / len, dy / len)
        } else {
            (0.0, -1.0)
        };

        let (ecx, ecy) = if let (Some(p0), Some(pe)) = (
            mapper.map_point(cx_px, cy_px),
            mapper.map_point(cx_px + ex_px, cy_px + ey_px),
        ) {
            let dx = pe[0] - p0[0];
            let dy = pe[1] - p0[1];
            let len = dx.hypot(dy).max(1e-12);
            (dx / len, dy / len)
        } else {
            (-1.0, 0.0)
        };

        let pa = beam.pa_deg.to_radians();
        let (spa, cpa) = pa.sin_cos();
        let ux = cpa * ncx + spa * ecx;
        let uy = cpa * ncy + spa * ecy;
        let ulen = ux.hypot(uy).max(1e-12);
        let u_maj = (ux / ulen, uy / ulen);
        let u_min = (-u_maj.1, u_maj.0);

        let a_pt = (0.5 * (beam.major_deg / deg_per_px) * pt_per_px).max(1.5);
        let b_pt = (0.5 * (beam.minor_deg / deg_per_px) * pt_per_px).max(1.2);
        let half_w = (a_pt * u_maj.0).hypot(b_pt * u_min.0);
        let half_h = (a_pt * u_maj.1).hypot(b_pt * u_min.1);

        let pad_pt = (beam.pad_frac.clamp(0.01, 0.25) * pb.width.min(pb.height)).max(4.0);
        let box_pad = if beam.frame { 3.5 } else { 0.0 };
        let c_low = beam.corner.to_ascii_lowercase();
        let bcx = if c_low.contains("right") {
            pb.right() - pad_pt - box_pad - half_w
        } else {
            pb.x + pad_pt + box_pad + half_w
        };
        let bcy = if c_low.contains("top") {
            pb.y + pad_pt + box_pad + half_h
        } else {
            pb.bottom() - pad_pt - box_pad - half_h
        };

        if beam.frame {
            let frame_rect = Rect::new(
                bcx - half_w - box_pad,
                bcy - half_h - box_pad,
                2.0 * (half_w + box_pad),
                2.0 * (half_h + box_pad),
            );
            fill_stroke_rect(
                surface,
                frame_rect,
                Some(theme.legend_facecolor.with_alpha(0.85)),
                Some((theme.axes_edgecolor, 0.6)),
            );
        }

        let fc = beam
            .facecolor_hex
            .as_deref()
            .and_then(|h| Color::from_hex(h).ok())
            .unwrap_or_else(|| {
                if has_img && !beam.frame {
                    Color::WHITE.with_alpha(0.82)
                } else {
                    theme.axes_edgecolor.with_alpha(0.38)
                }
            });
        let ec = beam
            .edgecolor_hex
            .as_deref()
            .and_then(|h| Color::from_hex(h).ok())
            .unwrap_or(if has_img && !beam.frame {
                Color::WHITE
            } else {
                theme.axes_edgecolor
            });

        const STEPS: usize = 48;
        let mut pts = Vec::with_capacity(STEPS);
        for k in 0..STEPS {
            let t = (k as f64 / STEPS as f64) * TAU;
            let (st, ct) = t.sin_cos();
            pts.push([
                bcx + a_pt * ct * u_maj.0 + b_pt * st * u_min.0,
                bcy + a_pt * ct * u_maj.1 + b_pt * st * u_min.1,
            ]);
        }
        fill_stroke_polygon(surface, &pts, Some(fc), Some((ec, 0.75)));
    }

    // 4. Angular sky scalebar
    if let Some(ref sb) = wcs.scalebar
        && sb.length_deg.is_finite()
        && sb.length_deg > 0.0
    {
        let (deg_per_px, _) = wcs.local_scale_and_north(cx_px, cy_px);
        let bar_len_pt = ((sb.length_deg / deg_per_px) * pt_per_px_x).clamp(4.0, 0.8 * pb.width);
        let lbl_text = sb
            .label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| plotato_geo::format_angular_length(sb.length_deg));
        let font_sz = theme.tick_label_size;
        let (tw, th) = estimate_text_size(&lbl_text, font_sz, false);
        let lw = if sb.linewidth.is_finite() && sb.linewidth > 0.0 {
            sb.linewidth
        } else {
            1.8
        };
        let fg = sb
            .color_hex
            .as_deref()
            .and_then(|h| Color::from_hex(h).ok())
            .unwrap_or(if has_img && !sb.frame {
                Color::WHITE
            } else {
                theme.axes_edgecolor
            });

        let pad_pt = (sb.pad_frac.clamp(0.01, 0.25) * pb.width.min(pb.height)).max(4.0);
        let box_pad = if sb.frame { 4.0 } else { 0.0 };
        let gap = 2.5;
        let content_w = bar_len_pt.max(tw);
        let content_h = th + gap + lw.max(2.0);
        let box_w = content_w + 2.0 * box_pad;
        let box_h = content_h + 2.0 * box_pad;

        let c_low = sb.corner.to_ascii_lowercase();
        let bx = if c_low.contains("left") {
            pb.x + pad_pt
        } else {
            pb.right() - pad_pt - box_w
        };
        let by = if c_low.contains("top") {
            pb.y + pad_pt
        } else {
            pb.bottom() - pad_pt - box_h
        };

        if sb.frame {
            fill_stroke_rect(
                surface,
                Rect::new(bx, by, box_w, box_h),
                Some(theme.legend_facecolor.with_alpha(0.85)),
                Some((theme.axes_edgecolor, 0.6)),
            );
        }

        let mid_x = bx + 0.5 * box_w;
        draw_text_anchored(
            surface,
            fonts,
            &lbl_text,
            [mid_x, by + box_pad + 0.5 * th],
            AnchoredTextStyle {
                font_size: font_sz,
                weight: FontWeight::Normal,
                color: fg,
                align: TextAlign::Center,
                rotation_deg: 0.0,
            },
        );
        let bar_y = by + box_pad + th + gap + 0.5 * lw;
        stroke_line(
            surface,
            [mid_x - 0.5 * bar_len_pt, bar_y],
            [mid_x + 0.5 * bar_len_pt, bar_y],
            fg,
            lw,
            &[],
            LineCap::Butt,
        );
    }
}
