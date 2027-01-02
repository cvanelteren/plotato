use super::super::*;
use super::reservations::GridReservations;

pub(super) struct DimensionInputs<'a> {
    pub(super) spec: &'a FigureSpec,
    pub(super) width_ratios: &'a [f64],
    pub(super) height_ratios: &'a [f64],
    pub(super) suptitle_clean: Option<&'a str>,
    pub(super) span_x_text: Option<&'a (String, f64)>,
    pub(super) span_y_text: Option<&'a (String, f64)>,
    pub(super) theme: &'a Theme,
}

pub(super) struct LabelBands {
    pub(super) suptitle_w: f64,
    pub(super) suptitle_h: f64,
    pub(super) suptitle_band: f64,
    pub(super) span_x_h: f64,
    pub(super) span_x_band: f64,
    pub(super) span_y_h: f64,
    pub(super) span_y_band: f64,
    pub(super) left_labels_h: f64,
    pub(super) right_labels_h: f64,
    pub(super) top_labels_h: f64,
    pub(super) bottom_labels_h: f64,
    pub(super) left_labels_band: f64,
    pub(super) right_labels_band: f64,
    pub(super) top_labels_band: f64,
    pub(super) bottom_labels_band: f64,
}

pub(super) struct SolvedDimensions {
    pub(super) col_x: Vec<f64>,
    pub(super) col_w: Vec<f64>,
    pub(super) row_y: Vec<f64>,
    pub(super) row_h: Vec<f64>,
    pub(super) col_left_axes_pad: Vec<f64>,
    pub(super) col_right_axes_pad: Vec<f64>,
    pub(super) row_top_axes_pad: Vec<f64>,
    pub(super) row_bottom_axes_pad: Vec<f64>,
    pub(super) col_left_pad: Vec<f64>,
    pub(super) col_right_pad: Vec<f64>,
    pub(super) row_top_pad: Vec<f64>,
    pub(super) row_bottom_pad: Vec<f64>,
    pub(super) left_pad: f64,
    pub(super) right_pad: f64,
    pub(super) top_pad: f64,
    pub(super) figure_width_pt: f64,
    pub(super) figure_height_pt: f64,
    pub(super) grid_x0: f64,
    pub(super) grid_x1: f64,
    pub(super) grid_y0: f64,
    pub(super) grid_y1: f64,
    pub(super) grid_rect: Rect,
    pub(super) chrome_sx: f64,
    pub(super) chrome_sy: f64,
    pub(super) bands: LabelBands,
}

impl SolvedDimensions {
    #[inline]
    pub(super) fn scale_x(&self, v: f64) -> f64 {
        if self.chrome_sx < 1.0 {
            v * self.chrome_sx
        } else {
            v
        }
    }

    #[inline]
    pub(super) fn scale_y(&self, v: f64) -> f64 {
        if self.chrome_sy < 1.0 {
            v * self.chrome_sy
        } else {
            v
        }
    }

    #[inline]
    pub(super) fn scale_side(&self, side: Side, v: f64) -> f64 {
        match side {
            Side::Left | Side::Right => self.scale_x(v),
            Side::Top | Side::Bottom => self.scale_y(v),
        }
    }
}

pub(super) fn solve_grid_dimensions(
    inputs: &DimensionInputs<'_>,
    reservations: GridReservations,
) -> SolvedDimensions {
    let spec = inputs.spec;
    let theme = inputs.theme;
    let width_ratios = inputs.width_ratios;
    let height_ratios = inputs.height_ratios;
    let nrows = spec.grid.nrows;
    let ncols = spec.grid.ncols;

    let GridReservations {
        mut fig_guides_res,
        max_fig_outer_horiz_legend_w,
        max_fig_outer_vert_legend_h,
        mut col_left_axes_pad,
        mut col_right_axes_pad,
        mut row_top_axes_pad,
        mut row_bottom_axes_pad,
        mut col_left_pad,
        mut col_right_pad,
        mut row_top_pad,
        mut row_bottom_pad,
        mut col_left_attach,
        mut col_right_attach,
        mut row_top_attach,
        mut row_bottom_attach,
    } = reservations;

    // 8. Outer figure margins (suptitle, span labels, grid super-labels, figure-level guides, outer_pad_pt)
    let outer_pad = spec.grid.outer_pad_pt.max(0.0);
    let mut left_pad = spec
        .grid
        .left_pad_pt
        .filter(|v| v.is_finite())
        .unwrap_or(outer_pad)
        .max(0.0);
    let mut right_pad = spec
        .grid
        .right_pad_pt
        .filter(|v| v.is_finite())
        .unwrap_or(outer_pad)
        .max(0.0);
    let mut top_pad = spec
        .grid
        .top_pad_pt
        .filter(|v| v.is_finite())
        .unwrap_or(outer_pad)
        .max(0.0);
    let mut bottom_pad = spec
        .grid
        .bottom_pad_pt
        .filter(|v| v.is_finite())
        .unwrap_or(outer_pad)
        .max(0.0);
    let inner_pad = spec.grid.inner_pad_pt.max(0.0);
    let explicit_wspace = spec
        .grid
        .wspace_pt
        .filter(|v| v.is_finite())
        .map(|v| v.max(0.0));
    let explicit_hspace = spec
        .grid
        .hspace_pt
        .filter(|v| v.is_finite())
        .map(|v| v.max(0.0));
    let has_explicit_wspace = explicit_wspace.is_some();
    let has_explicit_hspace = explicit_hspace.is_some();
    let mut wspace = explicit_wspace.unwrap_or(inner_pad);
    let mut hspace = explicit_hspace.unwrap_or(inner_pad);

    let (suptitle_w, suptitle_h) = inputs
        .suptitle_clean
        .map(|s| {
            measure_text(
                s,
                theme.suptitle_size,
                theme.suptitle_weight == FontWeight::Bold,
                theme,
            )
        })
        .unwrap_or((0.0, 0.0));
    let mut suptitle_band = if inputs.suptitle_clean.is_some() {
        suptitle_h + theme.suptitle_pad
    } else {
        0.0
    };

    let span_x_h = inputs
        .span_x_text
        .map(|(s, rot)| {
            let (w, h) = measure_text(s, theme.label_size, false, theme);
            rotated_label_extents(w, h, *rot).1
        })
        .unwrap_or(0.0);
    let mut span_x_band = if inputs.span_x_text.is_some() {
        theme.label_pad + span_x_h
    } else {
        0.0
    };

    let span_y_h = inputs
        .span_y_text
        .map(|(s, rot)| {
            let (w, h) = measure_text(s, theme.label_size, false, theme);
            rotated_label_extents(w, h, *rot).0
        })
        .unwrap_or(0.0);
    let mut span_y_band = if inputs.span_y_text.is_some() {
        theme.label_pad + span_y_h
    } else {
        0.0
    };

    let grid_label_h = |labels: &[String]| -> f64 {
        labels
            .iter()
            .filter_map(|s| {
                let t = s.trim();
                if t.is_empty() {
                    None
                } else {
                    Some(measure_text(t, theme.label_size, true, theme).1)
                }
            })
            .fold(0.0_f64, f64::max)
    };
    let left_labels_h = grid_label_h(&spec.grid.left_labels);
    let right_labels_h = grid_label_h(&spec.grid.right_labels);
    let top_labels_h = grid_label_h(&spec.grid.top_labels);
    let bottom_labels_h = grid_label_h(&spec.grid.bottom_labels);

    let mut left_labels_band = if left_labels_h > 0.0 {
        theme.label_pad + left_labels_h
    } else {
        0.0
    };
    let mut right_labels_band = if right_labels_h > 0.0 {
        theme.label_pad + right_labels_h
    } else {
        0.0
    };
    let mut top_labels_band = if top_labels_h > 0.0 {
        theme.label_pad + top_labels_h
    } else {
        0.0
    };
    let mut bottom_labels_band = if bottom_labels_h > 0.0 {
        theme.label_pad + bottom_labels_h
    } else {
        0.0
    };

    let mut fig_left =
        left_pad + fig_guides_res.left + left_labels_band + span_y_band + col_left_pad[0];
    let mut fig_right =
        col_right_pad[ncols - 1] + right_labels_band + fig_guides_res.right + right_pad;
    let mut fig_top =
        top_pad + suptitle_band + fig_guides_res.top + top_labels_band + row_top_pad[0];
    let mut fig_bottom = row_bottom_pad[nrows - 1]
        + span_x_band
        + bottom_labels_band
        + fig_guides_res.bottom
        + bottom_pad;

    let col_gap_at = |c: usize,
                      ws: f64,
                      cr_pad: &[f64],
                      cl_pad: &[f64],
                      cr_att: &[f64],
                      cl_att: &[f64]|
     -> f64 {
        if has_explicit_wspace {
            let att = cr_att[c] + cl_att[c + 1];
            if att > 0.0 {
                att + ws.max(cl_pad[c + 1] - cl_att[c + 1] + inner_pad)
            } else {
                ws
            }
        } else {
            cr_pad[c] + ws + cl_pad[c + 1]
        }
    };
    let row_gap_at = |r: usize,
                      hs: f64,
                      rb_pad: &[f64],
                      rt_pad: &[f64],
                      rb_att: &[f64],
                      rt_att: &[f64]|
     -> f64 {
        if has_explicit_hspace {
            let att = rb_att[r] + rt_att[r + 1];
            if att > 0.0 {
                att + hs.max(rt_pad[r + 1] - rt_att[r + 1] + inner_pad)
            } else {
                hs
            }
        } else {
            rb_pad[r] + hs + rt_pad[r + 1]
        }
    };

    let mut inter_col_gaps: f64 = (0..ncols.saturating_sub(1))
        .map(|c| {
            col_gap_at(
                c,
                wspace,
                &col_right_pad,
                &col_left_pad,
                &col_right_attach,
                &col_left_attach,
            )
        })
        .sum();
    let mut inter_row_gaps: f64 = (0..nrows.saturating_sub(1))
        .map(|r| {
            row_gap_at(
                r,
                hspace,
                &row_bottom_pad,
                &row_top_pad,
                &row_bottom_attach,
                &row_top_attach,
            )
        })
        .sum();

    let mut chrome_sx = 1.0_f64;
    let mut chrome_sy = 1.0_f64;

    // 9. Determine column widths, row heights, and figure size
    let (col_w, row_h, mut figure_width_pt, mut figure_height_pt) = if let Some((w_in, h_in)) =
        spec.size_in
    {
        const MIN_CELL_PT: f64 = 10.0;
        let fw = inches_to_pt(w_in).max(1.0);
        let fh = inches_to_pt(h_in).max(1.0);
        let min_avail_w = (MIN_CELL_PT * ncols as f64).min(0.5 * fw);
        let min_avail_h = (MIN_CELL_PT * nrows as f64).min(0.5 * fh);

        let overhead_w = fig_left + inter_col_gaps + fig_right;
        let (pad_sx, c_sx) = if fw - overhead_w >= min_avail_w {
            (1.0, 1.0)
        } else {
            let pad_w = left_pad + right_pad + (ncols.saturating_sub(1) as f64) * wspace;
            let chrome_w = (overhead_w - pad_w).max(0.0);
            let budget_w = (fw - min_avail_w).max(0.0);
            if chrome_w <= budget_w {
                let psx = if pad_w > 0.0 {
                    ((budget_w - chrome_w) / pad_w).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (psx, 1.0)
            } else {
                let csx = if chrome_w > 0.0 {
                    (budget_w / chrome_w).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (0.0, csx)
            }
        };

        let overhead_h = fig_top + inter_row_gaps + fig_bottom;
        let (pad_sy, c_sy) = if fh - overhead_h >= min_avail_h {
            (1.0, 1.0)
        } else {
            let pad_h = top_pad + bottom_pad + (nrows.saturating_sub(1) as f64) * hspace;
            let chrome_h = (overhead_h - pad_h).max(0.0);
            let budget_h = (fh - min_avail_h).max(0.0);
            if chrome_h <= budget_h {
                let psy = if pad_h > 0.0 {
                    ((budget_h - chrome_h) / pad_h).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (psy, 1.0)
            } else {
                let csy = if chrome_h > 0.0 {
                    (budget_h / chrome_h).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (0.0, csy)
            }
        };

        chrome_sx = c_sx;
        chrome_sy = c_sy;

        if pad_sx < 1.0 || chrome_sx < 1.0 {
            left_pad *= pad_sx;
            right_pad *= pad_sx;
            wspace *= pad_sx;
            if chrome_sx < 1.0 {
                for v in &mut col_left_pad {
                    *v *= chrome_sx;
                }
                for v in &mut col_right_pad {
                    *v *= chrome_sx;
                }
                for v in &mut col_left_axes_pad {
                    *v *= chrome_sx;
                }
                for v in &mut col_right_axes_pad {
                    *v *= chrome_sx;
                }
                for v in &mut col_left_attach {
                    *v *= chrome_sx;
                }
                for v in &mut col_right_attach {
                    *v *= chrome_sx;
                }
                left_labels_band *= chrome_sx;
                right_labels_band *= chrome_sx;
                span_y_band *= chrome_sx;
                fig_guides_res.left *= chrome_sx;
                fig_guides_res.right *= chrome_sx;
            }
            fig_left =
                left_pad + fig_guides_res.left + left_labels_band + span_y_band + col_left_pad[0];
            fig_right =
                col_right_pad[ncols - 1] + right_labels_band + fig_guides_res.right + right_pad;
            inter_col_gaps = (0..ncols.saturating_sub(1))
                .map(|c| {
                    col_gap_at(
                        c,
                        wspace,
                        &col_right_pad,
                        &col_left_pad,
                        &col_right_attach,
                        &col_left_attach,
                    )
                })
                .sum();
        }

        if pad_sy < 1.0 || chrome_sy < 1.0 {
            top_pad *= pad_sy;
            bottom_pad *= pad_sy;
            hspace *= pad_sy;
            if chrome_sy < 1.0 {
                for v in &mut row_top_pad {
                    *v *= chrome_sy;
                }
                for v in &mut row_bottom_pad {
                    *v *= chrome_sy;
                }
                for v in &mut row_top_axes_pad {
                    *v *= chrome_sy;
                }
                for v in &mut row_bottom_axes_pad {
                    *v *= chrome_sy;
                }
                for v in &mut row_top_attach {
                    *v *= chrome_sy;
                }
                for v in &mut row_bottom_attach {
                    *v *= chrome_sy;
                }
                suptitle_band *= chrome_sy;
                top_labels_band *= chrome_sy;
                bottom_labels_band *= chrome_sy;
                span_x_band *= chrome_sy;
                fig_guides_res.top *= chrome_sy;
                fig_guides_res.bottom *= chrome_sy;
            }
            fig_top =
                top_pad + suptitle_band + fig_guides_res.top + top_labels_band + row_top_pad[0];
            fig_bottom = row_bottom_pad[nrows - 1]
                + span_x_band
                + bottom_labels_band
                + fig_guides_res.bottom
                + bottom_pad;
            inter_row_gaps = (0..nrows.saturating_sub(1))
                .map(|r| {
                    row_gap_at(
                        r,
                        hspace,
                        &row_bottom_pad,
                        &row_top_pad,
                        &row_bottom_attach,
                        &row_top_attach,
                    )
                })
                .sum();
        }

        let avail_w = (fw - fig_left - inter_col_gaps - fig_right).max(0.0);
        let avail_h = (fh - fig_top - inter_row_gaps - fig_bottom).max(0.0);
        let sum_wr: f64 = width_ratios.iter().sum();
        let sum_hr: f64 = height_ratios.iter().sum();
        let cw: Vec<f64> = width_ratios
            .iter()
            .map(|r| avail_w * (r / sum_wr))
            .collect();
        let rh: Vec<f64> = height_ratios
            .iter()
            .map(|r| avail_h * (r / sum_hr))
            .collect();
        (cw, rh, fw, fh)
    } else {
        let ref_w = inches_to_pt(spec.grid.ref_width_in);
        let ref_h = ref_w / spec.grid.ref_aspect;
        let cw: Vec<f64> = width_ratios.iter().map(|r| ref_w * r).collect();
        let rh: Vec<f64> = height_ratios.iter().map(|r| ref_h * r).collect();
        let total_cells_w: f64 = cw.iter().sum();
        let total_cells_h: f64 = rh.iter().sum();
        let mut fw = fig_left + total_cells_w + inter_col_gaps + fig_right;
        let mut fh = fig_top + total_cells_h + inter_row_gaps + fig_bottom;

        // Ensure figure-level outer legends or suptitle don't clip horizontally/vertically
        let min_fw = max_fig_outer_horiz_legend_w.max(suptitle_w) + left_pad + right_pad;
        if fw < min_fw {
            let extra = 0.5 * (min_fw - fw);
            fig_left += extra;
            fw = min_fw;
        }
        let min_fh = max_fig_outer_vert_legend_h + top_pad + bottom_pad;
        if fh < min_fh {
            let extra = 0.5 * (min_fh - fh);
            fig_top += extra;
            fh = min_fh;
        }
        (cw, rh, fw, fh)
    };

    // 10. Compute exact col_x and row_y
    let mut col_x = Vec::with_capacity(ncols);
    let mut cur_x = fig_left;
    for (c, &w) in col_w.iter().enumerate() {
        col_x.push(cur_x);
        cur_x += w;
        if c + 1 < ncols {
            cur_x += col_gap_at(
                c,
                wspace,
                &col_right_pad,
                &col_left_pad,
                &col_right_attach,
                &col_left_attach,
            );
        }
    }

    let mut row_y = Vec::with_capacity(nrows);
    let mut cur_y = fig_top;
    for (r, &h) in row_h.iter().enumerate() {
        row_y.push(cur_y);
        cur_y += h;
        if r + 1 < nrows {
            cur_y += row_gap_at(
                r,
                hspace,
                &row_bottom_pad,
                &row_top_pad,
                &row_bottom_attach,
                &row_top_attach,
            );
        }
    }

    // Clamp figure dimensions cleanly if size_in was tiny
    figure_width_pt = figure_width_pt.max(1.0);
    figure_height_pt = figure_height_pt.max(1.0);

    let grid_x0 = col_x[0];
    let grid_x1 = (col_x[ncols - 1] + col_w[ncols - 1]).min(figure_width_pt);
    let grid_y0 = row_y[0];
    let grid_y1 = (row_y[nrows - 1] + row_h[nrows - 1]).min(figure_height_pt);
    let grid_rect = Rect::new(
        grid_x0,
        grid_y0,
        (grid_x1 - grid_x0).max(0.0),
        (grid_y1 - grid_y0).max(0.0),
    );

    SolvedDimensions {
        col_x,
        col_w,
        row_y,
        row_h,
        col_left_axes_pad,
        col_right_axes_pad,
        row_top_axes_pad,
        row_bottom_axes_pad,
        col_left_pad,
        col_right_pad,
        row_top_pad,
        row_bottom_pad,
        left_pad,
        right_pad,
        top_pad,
        figure_width_pt,
        figure_height_pt,
        grid_x0,
        grid_x1,
        grid_y0,
        grid_y1,
        grid_rect,
        chrome_sx,
        chrome_sy,
        bands: LabelBands {
            suptitle_w,
            suptitle_h,
            suptitle_band,
            span_x_h,
            span_x_band,
            span_y_h,
            span_y_band,
            left_labels_h,
            right_labels_h,
            top_labels_h,
            bottom_labels_h,
            left_labels_band,
            right_labels_band,
            top_labels_band,
            bottom_labels_band,
        },
    }
}
