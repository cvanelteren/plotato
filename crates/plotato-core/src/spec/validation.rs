use super::*;

pub(super) fn validate_series(series: &SeriesSpec) -> Result<(), CoreError> {
    match series {
        SeriesSpec::Line { x, y, .. } => {
            if x.len() != y.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Line: x.len() ({}) != y.len() ({})",
                    x.len(),
                    y.len()
                )));
            }
        }
        SeriesSpec::Scatter {
            x,
            y,
            sizes,
            c_values,
            source_len,
            source_indices,
            ..
        } => {
            if x.len() != y.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Scatter: x.len() ({}) != y.len() ({})",
                    x.len(),
                    y.len()
                )));
            }
            if !sizes.is_empty() && sizes.len() != 1 && sizes.len() != x.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Scatter: sizes.len() ({}) incompatible with x.len() ({})",
                    sizes.len(),
                    x.len()
                )));
            }
            if let Some(cv) = c_values
                && cv.len() != x.len()
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Scatter: c_values.len() ({}) != x.len() ({})",
                    cv.len(),
                    x.len()
                )));
            }
            if let Some(slen) = source_len
                && *slen < x.len()
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Scatter: source_len ({slen}) < x.len() ({})",
                    x.len()
                )));
            }
            if let Some(idxs) = source_indices {
                if idxs.len() != x.len() {
                    return Err(CoreError::DataLengthMismatch(format!(
                        "Scatter: source_indices.len() ({}) != x.len() ({})",
                        idxs.len(),
                        x.len()
                    )));
                }
                if let Some(slen) = source_len
                    && idxs.iter().any(|&i| i >= *slen)
                {
                    return Err(CoreError::InvalidSpec(format!(
                        "Scatter: source_indices contains index >= source_len ({slen})"
                    )));
                }
            }
        }
        SeriesSpec::Bar {
            positions,
            heights,
            bottoms,
            ..
        } => {
            if positions.len() != heights.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Bar: positions.len() ({}) != heights.len() ({})",
                    positions.len(),
                    heights.len()
                )));
            }
            if let Some(b) = bottoms
                && b.len() != heights.len()
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Bar: bottoms.len() ({}) != heights.len() ({})",
                    b.len(),
                    heights.len()
                )));
            }
        }
        SeriesSpec::FillBetween { x, y1, y2, .. } => {
            if x.len() != y1.len() || x.len() != y2.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "FillBetween: lengths x={}, y1={}, y2={} do not match",
                    x.len(),
                    y1.len(),
                    y2.len()
                )));
            }
        }
        SeriesSpec::ErrorBar {
            x,
            y,
            xerr,
            yerr,
            xerr_low,
            yerr_low,
            ..
        } => {
            if x.len() != y.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "ErrorBar: x.len() ({}) != y.len() ({})",
                    x.len(),
                    y.len()
                )));
            }
            if let Some(xe) = xerr
                && xe.len() != x.len()
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "ErrorBar: xerr.len() ({}) != x.len() ({})",
                    xe.len(),
                    x.len()
                )));
            }
            if let Some(ye) = yerr
                && ye.len() != y.len()
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "ErrorBar: yerr.len() ({}) != y.len() ({})",
                    ye.len(),
                    y.len()
                )));
            }
            if let Some(xel) = xerr_low
                && xel.len() != x.len()
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "ErrorBar: xerr_low.len() ({}) != x.len() ({})",
                    xel.len(),
                    x.len()
                )));
            }
            if let Some(yel) = yerr_low
                && yel.len() != y.len()
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "ErrorBar: yerr_low.len() ({}) != y.len() ({})",
                    yel.len(),
                    y.len()
                )));
            }
        }
        SeriesSpec::Image {
            data, nrows, ncols, ..
        } => {
            let expected = nrows.checked_mul(*ncols).ok_or_else(|| {
                CoreError::InvalidSpec(format!("Image: nrows*ncols ({nrows}x{ncols}) overflows"))
            })?;
            if data.len() != expected {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Image: data.len() ({}) != nrows*ncols ({expected})",
                    data.len()
                )));
            }
        }
        SeriesSpec::GeoRaster {
            values,
            rgba,
            nrows,
            ncols,
            x_bounds,
            y_bounds,
            ..
        } => {
            let expected = nrows.checked_mul(*ncols).ok_or_else(|| {
                CoreError::InvalidSpec(format!(
                    "GeoRaster: nrows*ncols ({nrows}x{ncols}) overflows"
                ))
            })?;
            if let Some(buf) = rgba {
                let expected_bytes = expected.checked_mul(4).ok_or_else(|| {
                    CoreError::InvalidSpec(format!(
                        "GeoRaster: rgba buffer size ({nrows}x{ncols}x4) overflows"
                    ))
                })?;
                if buf.len() != expected_bytes {
                    return Err(CoreError::DataLengthMismatch(format!(
                        "GeoRaster: rgba.len() ({}) != nrows*ncols*4 ({expected_bytes})",
                        buf.len()
                    )));
                }
            } else if values.len() != expected {
                return Err(CoreError::DataLengthMismatch(format!(
                    "GeoRaster: values.len() ({}) != nrows*ncols ({expected})",
                    values.len()
                )));
            }
            if !x_bounds.0.is_finite()
                || !x_bounds.1.is_finite()
                || !y_bounds.0.is_finite()
                || !y_bounds.1.is_finite()
                || x_bounds.0 == x_bounds.1
                || y_bounds.0 == y_bounds.1
            {
                return Err(CoreError::InvalidSpec(format!(
                    "GeoRaster: bounds x={x_bounds:?}, y={y_bounds:?} must be finite and non-degenerate"
                )));
            }
        }
        SeriesSpec::QuadMesh {
            x_edges,
            y_edges,
            z,
            nrows,
            ncols,
            ..
        } => {
            let expected_z = nrows.checked_mul(*ncols).ok_or_else(|| {
                CoreError::InvalidSpec(format!("QuadMesh: nrows*ncols ({nrows}x{ncols}) overflows"))
            })?;
            let expected_x = ncols.checked_add(1).ok_or_else(|| {
                CoreError::InvalidSpec(format!("QuadMesh: ncols+1 ({ncols}) overflows"))
            })?;
            let expected_y = nrows.checked_add(1).ok_or_else(|| {
                CoreError::InvalidSpec(format!("QuadMesh: nrows+1 ({nrows}) overflows"))
            })?;
            let expected_2d = expected_y.checked_mul(expected_x).ok_or_else(|| {
                CoreError::InvalidSpec(format!(
                    "QuadMesh: (nrows+1)*(ncols+1) ({expected_y}x{expected_x}) overflows"
                ))
            })?;
            let ok_1d = x_edges.len() == expected_x && y_edges.len() == expected_y;
            let ok_2d = x_edges.len() == expected_2d && y_edges.len() == expected_2d;
            if z.len() != expected_z || (!ok_1d && !ok_2d) {
                return Err(CoreError::DataLengthMismatch(format!(
                    "QuadMesh: expected 1D edges ({expected_x}, {expected_y}) or 2D corners ({expected_2d}, {expected_2d}) and z={expected_z}, got x_edges={}, y_edges={}, z={}",
                    x_edges.len(),
                    y_edges.len(),
                    z.len()
                )));
            }
        }
        SeriesSpec::GeoMesh {
            lons,
            lats,
            cell_offsets,
            values,
            ..
        } => {
            if lons.len() != lats.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "GeoMesh: lons.len() ({}) != lats.len() ({})",
                    lons.len(),
                    lats.len()
                )));
            }
            if cell_offsets.len() != values.len() + 1 {
                return Err(CoreError::DataLengthMismatch(format!(
                    "GeoMesh: cell_offsets.len() ({}) != values.len() + 1 ({})",
                    cell_offsets.len(),
                    values.len() + 1
                )));
            }
            if cell_offsets.first().copied() != Some(0) {
                return Err(CoreError::InvalidSpec(
                    "GeoMesh: cell_offsets must start at 0".to_string(),
                ));
            }
            if cell_offsets.last().copied() != Some(lons.len()) {
                return Err(CoreError::InvalidSpec(format!(
                    "GeoMesh: cell_offsets last entry ({:?}) != vertex count ({})",
                    cell_offsets.last(),
                    lons.len()
                )));
            }
            if cell_offsets.windows(2).any(|w| w[1] < w[0]) {
                return Err(CoreError::InvalidSpec(
                    "GeoMesh: cell_offsets must be non-decreasing".to_string(),
                ));
            }
        }
        SeriesSpec::Contour {
            x,
            y,
            z,
            nrows,
            ncols,
            ..
        } => {
            let expected = nrows.checked_mul(*ncols).ok_or_else(|| {
                CoreError::InvalidSpec(format!(
                    "Grid series: nrows*ncols ({nrows}x{ncols}) overflows"
                ))
            })?;
            let ok_1d = x.len() == *ncols && y.len() == *nrows;
            let ok_2d = x.len() == expected && y.len() == expected;
            if z.len() != expected || (!ok_1d && !ok_2d) {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Grid series: incompatible x={}, y={}, z={} for {}x{}",
                    x.len(),
                    y.len(),
                    z.len(),
                    nrows,
                    ncols
                )));
            }
        }
        SeriesSpec::Surface3D {
            x,
            y,
            z,
            nrows,
            ncols,
            vertex_colors,
            ..
        } => {
            let expected = nrows.checked_mul(*ncols).ok_or_else(|| {
                CoreError::InvalidSpec(format!(
                    "Surface3D: nrows*ncols ({nrows}x{ncols}) overflows"
                ))
            })?;
            let ok_1d = x.len() == *ncols && y.len() == *nrows;
            let ok_2d = x.len() == expected && y.len() == expected;
            if z.len() != expected || (!ok_1d && !ok_2d) {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Surface3D: incompatible x={}, y={}, z={} for {}x{}",
                    x.len(),
                    y.len(),
                    z.len(),
                    nrows,
                    ncols
                )));
            }
            if let Some(vc) = vertex_colors
                && vc.len() != expected
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Surface3D: vertex_colors length ({}) != nrows*ncols ({expected})",
                    vc.len()
                )));
            }
        }
        SeriesSpec::Quiver { x, y, u, v, .. } => {
            if x.len() != y.len() || x.len() != u.len() || x.len() != v.len() {
                return Err(CoreError::DataLengthMismatch(
                    "Quiver: x, y, u, v must have equal lengths".to_string(),
                ));
            }
        }
        SeriesSpec::Scatter3D {
            x,
            y,
            z,
            sizes,
            c_values,
            ..
        } => {
            if x.len() != y.len() || x.len() != z.len() {
                return Err(CoreError::DataLengthMismatch(
                    "Scatter3D: x, y, z must have equal lengths".to_string(),
                ));
            }
            if !sizes.is_empty() && sizes.len() != 1 && sizes.len() != x.len() {
                return Err(CoreError::DataLengthMismatch(
                    "Scatter3D: incompatible sizes length".to_string(),
                ));
            }
            if let Some(cv) = c_values
                && cv.len() != x.len()
            {
                return Err(CoreError::DataLengthMismatch(
                    "Scatter3D: c_values length mismatch".to_string(),
                ));
            }
        }
        SeriesSpec::Line3D { x, y, z, .. } => {
            if x.len() != y.len() || x.len() != z.len() {
                return Err(CoreError::DataLengthMismatch(
                    "Line3D: x, y, z must have equal lengths".to_string(),
                ));
            }
        }
        SeriesSpec::Mesh3D {
            vertices,
            indices,
            vertex_colors,
            ..
        } => {
            if let Some(vc) = vertex_colors
                && vc.len() != vertices.len()
            {
                return Err(CoreError::DataLengthMismatch(
                    "Mesh3D: vertex_colors length != vertices length".to_string(),
                ));
            }
            let n = vertices.len();
            for tri in indices {
                if tri.iter().any(|&idx| idx as usize >= n) {
                    return Err(CoreError::InvalidSpec(format!(
                        "Mesh3D: triangle index out of bounds for {n} vertices"
                    )));
                }
            }
        }
        SeriesSpec::HexBin { x, y, .. } => {
            if x.len() != y.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "HexBin: x.len() ({}) != y.len() ({})",
                    x.len(),
                    y.len()
                )));
            }
        }
        SeriesSpec::Stem { x, y, .. } => {
            if x.len() != y.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Stem: x.len() ({}) != y.len() ({})",
                    x.len(),
                    y.len()
                )));
            }
        }
        SeriesSpec::Pie {
            values,
            labels,
            colors,
            explode,
            ..
        } => {
            if !labels.is_empty() && labels.len() != values.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Pie: labels.len() ({}) != values.len() ({})",
                    labels.len(),
                    values.len()
                )));
            }
            if !colors.is_empty() && colors.len() != values.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Pie: colors.len() ({}) != values.len() ({})",
                    colors.len(),
                    values.len()
                )));
            }
            if !explode.is_empty() && explode.len() != values.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Pie: explode.len() ({}) != values.len() ({})",
                    explode.len(),
                    values.len()
                )));
            }
        }
        SeriesSpec::StreamPlot {
            x,
            y,
            u,
            v,
            nrows,
            ncols,
            linewidth_field,
            ..
        } => {
            let expected = nrows.checked_mul(*ncols).ok_or_else(|| {
                CoreError::InvalidSpec(format!(
                    "StreamPlot: nrows*ncols ({nrows}x{ncols}) overflows"
                ))
            })?;
            let ok_1d = x.len() == *ncols && y.len() == *nrows;
            let ok_2d = x.len() == expected && y.len() == expected;
            if u.len() != expected || v.len() != expected || (!ok_1d && !ok_2d) {
                return Err(CoreError::DataLengthMismatch(format!(
                    "StreamPlot: incompatible x={}, y={}, u={}, v={} for {}x{}",
                    x.len(),
                    y.len(),
                    u.len(),
                    v.len(),
                    nrows,
                    ncols
                )));
            }
            if let Some(lwf) = linewidth_field
                && lwf.len() != expected
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "StreamPlot: linewidth_field len ({}) != nrows*ncols ({expected})",
                    lwf.len()
                )));
            }
        }
        SeriesSpec::Barbs {
            x,
            y,
            u,
            v,
            c_values,
            flip_barb,
            ..
        } => {
            if x.len() != y.len() || x.len() != u.len() || x.len() != v.len() {
                return Err(CoreError::DataLengthMismatch(
                    "Barbs: x, y, u, v must have equal lengths".to_string(),
                ));
            }
            if let Some(cv) = c_values
                && cv.len() != x.len()
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Barbs: c_values len ({}) != x len ({})",
                    cv.len(),
                    x.len()
                )));
            }
            if let Some(crate::geo_vectors::BarbFlip::PerPoint(flags)) = flip_barb
                && flags.len() != x.len()
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Barbs: flip_barb len ({}) != x len ({})",
                    flags.len(),
                    x.len()
                )));
            }
        }
        SeriesSpec::TriColor {
            x, y, z, triangles, ..
        }
        | SeriesSpec::TriContour {
            x, y, z, triangles, ..
        } => {
            if x.len() != y.len() || x.len() != z.len() {
                return Err(CoreError::DataLengthMismatch(
                    "Tri series: x, y, z must have equal lengths".to_string(),
                ));
            }
            if let Some(tris) = triangles {
                let n = x.len();
                for tri in tris {
                    if tri.iter().any(|&idx| idx as usize >= n) {
                        return Err(CoreError::InvalidSpec(format!(
                            "Tri series: triangle index out of bounds for {n} vertices"
                        )));
                    }
                }
            }
        }
        SeriesSpec::DisplayList { display_list, .. } => {
            display_list.validate()?;
        }
        SeriesSpec::Histogram { .. }
        | SeriesSpec::BoxPlot { .. }
        | SeriesSpec::ViolinPlot { .. } => {}
    }
    Ok(())
}
