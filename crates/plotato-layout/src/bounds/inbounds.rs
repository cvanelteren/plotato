use super::AxisAccumulator;
use plotato_core::{AxesSpec, SeriesSpec};

pub(super) fn collect_inbounds_y_acc(ax: &AxesSpec, x_window: (f64, f64)) -> AxisAccumulator {
    let (x_min, x_max) = (x_window.0.min(x_window.1), x_window.0.max(x_window.1));
    let mut y_acc = AxisAccumulator::new(&ax.config.yscale);

    for s in &ax.series {
        match s {
            SeriesSpec::Line {
                x,
                y,
                bounds_override,
                exclude_from_bounds,
                ..
            } => {
                if !*exclude_from_bounds {
                    if let Some((xb, yb)) = bounds_override {
                        let bx0 = xb[0].min(xb[1]);
                        let bx1 = xb[0].max(xb[1]);
                        if bx0.is_finite() && bx1.is_finite() && bx1 >= x_min && bx0 <= x_max {
                            y_acc.push_non_bar(yb[0]);
                            y_acc.push_non_bar(yb[1]);
                        }
                    } else {
                        let n = x.len().min(y.len());
                        for i in 0..n {
                            let xv = x[i];
                            if xv.is_finite() && xv >= x_min && xv <= x_max {
                                y_acc.push_non_bar(y[i]);
                            }
                        }
                    }
                }
            }
            SeriesSpec::Scatter { x, y, .. }
            | SeriesSpec::Quiver { x, y, .. }
            | SeriesSpec::HexBin { x, y, .. }
            | SeriesSpec::Barbs { x, y, .. } => {
                let n = x.len().min(y.len());
                for i in 0..n {
                    let xv = x[i];
                    if xv.is_finite() && xv >= x_min && xv <= x_max {
                        y_acc.push_non_bar(y[i]);
                    }
                }
            }
            SeriesSpec::Bar {
                positions,
                heights,
                bottoms,
                width,
                horizontal,
                ..
            } => {
                let n = positions.len().min(heights.len());
                let half_w = 0.5 * width.abs();
                if *horizontal {
                    for i in 0..n {
                        let b = bottoms
                            .as_ref()
                            .and_then(|bs| bs.get(i).copied())
                            .unwrap_or(0.0);
                        let h = heights[i];
                        if b.is_finite() && h.is_finite() {
                            let x0 = b.min(b + h);
                            let x1 = b.max(b + h);
                            if x1 >= x_min && x0 <= x_max {
                                let pos = positions[i];
                                if pos.is_finite() {
                                    y_acc.push_non_bar(pos - half_w);
                                    y_acc.push_non_bar(pos + half_w);
                                }
                            }
                        }
                    }
                } else {
                    let mut any_in = false;
                    for i in 0..n {
                        let pos = positions[i];
                        if pos.is_finite() && pos >= x_min && pos <= x_max {
                            let b = bottoms
                                .as_ref()
                                .and_then(|bs| bs.get(i).copied())
                                .unwrap_or(0.0);
                            let h = heights[i];
                            if b.is_finite() && h.is_finite() {
                                y_acc.push(b);
                                y_acc.push(b + h);
                                any_in = true;
                            }
                        }
                    }
                    if any_in && bottoms.is_none() {
                        y_acc.has_zero_anchored_bar = true;
                    }
                }
            }
            SeriesSpec::ErrorBar {
                x,
                y,
                yerr,
                yerr_low,
                ..
            } => {
                let n = x.len().min(y.len());
                for i in 0..n {
                    let xv = x[i];
                    if xv.is_finite() && xv >= x_min && xv <= x_max {
                        let yv = y[i];
                        if yv.is_finite() {
                            let y_up = yerr
                                .as_ref()
                                .and_then(|v| v.get(i).copied())
                                .filter(|v| v.is_finite() && *v >= 0.0);
                            let y_dn = match yerr_low {
                                Some(v) => v.get(i).copied().filter(|d| d.is_finite() && *d >= 0.0),
                                None => y_up,
                            };
                            y_acc.push_non_bar(yv);
                            if let Some(d) = y_dn {
                                y_acc.push_non_bar(yv - d);
                            }
                            if let Some(u) = y_up {
                                y_acc.push_non_bar(yv + u);
                            }
                        }
                    }
                }
            }
            SeriesSpec::FillBetween { x, y1, y2, .. } => {
                for (i, &xv) in x.iter().enumerate() {
                    if xv.is_finite() && xv >= x_min && xv <= x_max {
                        if let Some(&v1) = y1.get(i) {
                            y_acc.push_non_bar(v1);
                        }
                        if let Some(&v2) = y2.get(i) {
                            y_acc.push_non_bar(v2);
                        }
                    }
                }
            }
            SeriesSpec::Stem { x, y, baseline, .. } => {
                let n = x.len().min(y.len());
                let mut any_in = false;
                for i in 0..n {
                    let xv = x[i];
                    if xv.is_finite() && xv >= x_min && xv <= x_max {
                        y_acc.push_non_bar(y[i]);
                        any_in = true;
                    }
                }
                if any_in {
                    y_acc.push_non_bar(*baseline);
                }
            }
            SeriesSpec::DisplayList { display_list, .. } => {
                if !display_list.exclude_from_bounds
                    && let Some((xb, yb)) = display_list.data_bounds()
                    && xb[1] >= x_min
                    && xb[0] <= x_max
                {
                    y_acc.push_non_bar(yb[0]);
                    y_acc.push_non_bar(yb[1]);
                }
            }
            _ => {}
        }
    }

    y_acc
}

pub(super) fn collect_inbounds_x_acc(ax: &AxesSpec, y_window: (f64, f64)) -> AxisAccumulator {
    let (y_min, y_max) = (y_window.0.min(y_window.1), y_window.0.max(y_window.1));
    let mut x_acc = AxisAccumulator::new(&ax.config.xscale);

    for s in &ax.series {
        match s {
            SeriesSpec::Line {
                x,
                y,
                bounds_override,
                exclude_from_bounds,
                ..
            } => {
                if !*exclude_from_bounds {
                    if let Some((xb, yb)) = bounds_override {
                        let by0 = yb[0].min(yb[1]);
                        let by1 = yb[0].max(yb[1]);
                        if by0.is_finite() && by1.is_finite() && by1 >= y_min && by0 <= y_max {
                            x_acc.push_non_bar(xb[0]);
                            x_acc.push_non_bar(xb[1]);
                        }
                    } else {
                        let n = x.len().min(y.len());
                        for i in 0..n {
                            let yv = y[i];
                            if yv.is_finite() && yv >= y_min && yv <= y_max {
                                x_acc.push_non_bar(x[i]);
                            }
                        }
                    }
                }
            }
            SeriesSpec::Scatter { x, y, .. }
            | SeriesSpec::Quiver { x, y, .. }
            | SeriesSpec::HexBin { x, y, .. }
            | SeriesSpec::Barbs { x, y, .. }
            | SeriesSpec::Stem { x, y, .. } => {
                let n = x.len().min(y.len());
                for i in 0..n {
                    let yv = y[i];
                    if yv.is_finite() && yv >= y_min && yv <= y_max {
                        x_acc.push_non_bar(x[i]);
                    }
                }
            }
            SeriesSpec::Bar {
                positions,
                heights,
                bottoms,
                width,
                horizontal,
                ..
            } => {
                let n = positions.len().min(heights.len());
                let half_w = 0.5 * width.abs();
                if *horizontal {
                    let mut any_in = false;
                    for i in 0..n {
                        let pos = positions[i];
                        if pos.is_finite() && pos >= y_min && pos <= y_max {
                            let b = bottoms
                                .as_ref()
                                .and_then(|bs| bs.get(i).copied())
                                .unwrap_or(0.0);
                            let h = heights[i];
                            if b.is_finite() && h.is_finite() {
                                x_acc.push(b);
                                x_acc.push(b + h);
                                any_in = true;
                            }
                        }
                    }
                    if any_in && bottoms.is_none() {
                        x_acc.has_zero_anchored_bar = true;
                    }
                } else {
                    for i in 0..n {
                        let b = bottoms
                            .as_ref()
                            .and_then(|bs| bs.get(i).copied())
                            .unwrap_or(0.0);
                        let h = heights[i];
                        if b.is_finite() && h.is_finite() {
                            let y0 = b.min(b + h);
                            let y1 = b.max(b + h);
                            if y1 >= y_min && y0 <= y_max {
                                let pos = positions[i];
                                if pos.is_finite() {
                                    x_acc.push_non_bar(pos - half_w);
                                    x_acc.push_non_bar(pos + half_w);
                                }
                            }
                        }
                    }
                }
            }
            SeriesSpec::ErrorBar {
                x,
                y,
                xerr,
                xerr_low,
                ..
            } => {
                let n = x.len().min(y.len());
                for i in 0..n {
                    let yv = y[i];
                    if yv.is_finite() && yv >= y_min && yv <= y_max {
                        let xv = x[i];
                        if xv.is_finite() {
                            let x_up = xerr
                                .as_ref()
                                .and_then(|v| v.get(i).copied())
                                .filter(|v| v.is_finite() && *v >= 0.0);
                            let x_dn = match xerr_low {
                                Some(v) => v.get(i).copied().filter(|d| d.is_finite() && *d >= 0.0),
                                None => x_up,
                            };
                            x_acc.push_non_bar(xv);
                            if let Some(d) = x_dn {
                                x_acc.push_non_bar(xv - d);
                            }
                            if let Some(u) = x_up {
                                x_acc.push_non_bar(xv + u);
                            }
                        }
                    }
                }
            }
            SeriesSpec::FillBetween { x, y1, y2, .. } => {
                for (i, &xv) in x.iter().enumerate() {
                    if !xv.is_finite() {
                        continue;
                    }
                    let v1 = y1.get(i).copied().filter(|v| v.is_finite());
                    let v2 = y2.get(i).copied().filter(|v| v.is_finite());
                    let in_y = match (v1, v2) {
                        (Some(a), Some(b)) => a.min(b) <= y_max && a.max(b) >= y_min,
                        (Some(a), None) | (None, Some(a)) => a >= y_min && a <= y_max,
                        (None, None) => false,
                    };
                    if in_y {
                        x_acc.push_non_bar(xv);
                    }
                }
            }
            SeriesSpec::DisplayList { display_list, .. } => {
                if !display_list.exclude_from_bounds
                    && let Some((xb, yb)) = display_list.data_bounds()
                    && yb[1] >= y_min
                    && yb[0] <= y_max
                {
                    x_acc.push_non_bar(xb[0]);
                    x_acc.push_non_bar(xb[1]);
                }
            }
            _ => {}
        }
    }

    x_acc
}
