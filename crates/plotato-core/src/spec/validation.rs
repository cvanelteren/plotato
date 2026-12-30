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
            linewidths,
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
            if let Some(lws) = linewidths {
                if lws.is_empty() {
                    return Err(CoreError::InvalidSpec(
                        "Contour: linewidths sequence must not be empty".to_string(),
                    ));
                }
                if lws.iter().any(|&w| !w.is_finite() || w <= 0.0) {
                    return Err(CoreError::InvalidSpec(
                        "Contour: linewidths must be finite and positive".to_string(),
                    ));
                }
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
        SeriesSpec::Layer(l) => {
            l.validate()?;
        }
        SeriesSpec::Histogram { .. }
        | SeriesSpec::BoxPlot { .. }
        | SeriesSpec::ViolinPlot { .. } => {}
    }
    Ok(())
}

/// Validate a [`LayerSpec`] against dimension, length, index-range, extent, and opacity invariants.
pub(super) fn validate_layer(layer: &LayerSpec) -> Result<(), CoreError> {
    let alpha = layer.alpha();
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(CoreError::InvalidSpec(format!(
            "layer '{}': alpha ({alpha}) must be finite and in [0, 1]",
            layer.kind_name()
        )));
    }
    match layer {
        LayerSpec::Mesh(m) => validate_mesh_layer(m),
        LayerSpec::Points(p) => validate_points_layer(p),
        LayerSpec::Volume(v) => validate_volume_layer(v),
        LayerSpec::Isosurface(i) => validate_isosurface_layer(i),
        LayerSpec::Cube(c) => validate_cube_layer(c),
    }
}

fn validate_layer_color(
    color: &LayerColor,
    expected_len: usize,
    allow_empty_mapped: bool,
    ctx: &str,
) -> Result<(), CoreError> {
    match color {
        LayerColor::Solid { .. } => Ok(()),
        LayerColor::PerVertex { colors } if colors.len() != expected_len => {
            Err(CoreError::DataLengthMismatch(format!(
                "{ctx}: per-vertex colors length ({}) != expected ({expected_len})",
                colors.len()
            )))
        }
        LayerColor::PerVertex { .. } => Ok(()),
        LayerColor::Mapped { values, map } => {
            map.validate(ctx)?;
            if !(allow_empty_mapped && values.is_empty()) && values.len() != expected_len {
                return Err(CoreError::DataLengthMismatch(format!(
                    "{ctx}: mapped scalar values length ({}) != expected ({expected_len})",
                    values.len()
                )));
            }
            Ok(())
        }
    }
}

fn validate_mesh_layer(m: &MeshLayer) -> Result<(), CoreError> {
    let n = m.positions.len();
    if let Some(norms) = &m.normals
        && norms.len() != n
    {
        return Err(CoreError::DataLengthMismatch(format!(
            "MeshLayer: normals length ({}) != positions length ({n})",
            norms.len()
        )));
    }
    for tri in m.indices.iter() {
        if tri.iter().any(|&idx| idx as usize >= n) {
            return Err(CoreError::InvalidSpec(format!(
                "MeshLayer: triangle index {tri:?} out of bounds for {n} vertices"
            )));
        }
    }
    validate_layer_color(&m.color, n, false, "MeshLayer")?;
    if let Some(w) = &m.wireframe
        && (!w.width_pt.is_finite()
            || w.width_pt <= 0.0
            || !w.alpha.is_finite()
            || !(0.0..=1.0).contains(&w.alpha))
    {
        return Err(CoreError::InvalidSpec(
            "MeshLayer: wireframe width_pt must be finite/positive and alpha in [0, 1]".into(),
        ));
    }
    Ok(())
}

fn validate_points_layer(p: &PointsLayer) -> Result<(), CoreError> {
    if !p.radius_pt.is_finite() || p.radius_pt <= 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "PointsLayer: radius_pt ({}) must be finite and positive",
            p.radius_pt
        )));
    }
    if let Some(radii) = &p.radii_pt {
        if radii.len() != p.positions.len() {
            return Err(CoreError::DataLengthMismatch(format!(
                "PointsLayer: radii_pt length ({}) != positions length ({})",
                radii.len(),
                p.positions.len()
            )));
        }
        if radii.iter().any(|r| !r.is_finite() || *r <= 0.0) {
            return Err(CoreError::InvalidSpec(
                "PointsLayer: all radii_pt entries must be finite and positive".into(),
            ));
        }
    }
    validate_layer_color(&p.color, p.positions.len(), false, "PointsLayer")
}

fn validate_volume_layer(v: &VolumeLayer) -> Result<(), CoreError> {
    v.data.validate("VolumeLayer")?;
    v.map.validate("VolumeLayer")?;
    if !v.quality.is_finite() || v.quality <= 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "VolumeLayer: quality ({}) must be finite and positive",
            v.quality
        )));
    }
    if v.opacity.len() < 2 {
        return Err(CoreError::InvalidSpec(
            "VolumeLayer: opacity curve requires at least 2 control points".into(),
        ));
    }
    for pt in &v.opacity {
        if !pt[0].is_finite()
            || !pt[1].is_finite()
            || !(0.0..=1.0).contains(&pt[0])
            || !(0.0..=1.0).contains(&pt[1])
        {
            return Err(CoreError::InvalidSpec(format!(
                "VolumeLayer: opacity control point {pt:?} must be finite and in [0, 1]"
            )));
        }
    }
    if let Some(w) = v.opacity.windows(2).find(|w| w[1][0] < w[0][0]) {
        return Err(CoreError::InvalidSpec(format!(
            "VolumeLayer: opacity control points must be non-decreasing ({} > {})",
            w[0][0], w[1][0]
        )));
    }
    Ok(())
}

fn validate_isosurface_layer(i: &IsosurfaceLayer) -> Result<(), CoreError> {
    i.data.validate("IsosurfaceLayer")?;
    if i.levels.is_empty() || i.levels.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::InvalidSpec(
            "IsosurfaceLayer: levels must be non-empty and finite".into(),
        ));
    }
    validate_layer_color(&i.color, i.levels.len(), true, "IsosurfaceLayer")
}

fn validate_cube_layer(c: &ImageCubeLayer) -> Result<(), CoreError> {
    let [nt, nz, ny, nx] = c.dims;
    if nt == 0 || nz == 0 || ny == 0 || nx == 0 {
        return Err(CoreError::InvalidSpec(format!(
            "ImageCubeLayer: dims {:?} must all be non-zero",
            c.dims
        )));
    }
    let total = (nt as usize)
        .checked_mul(nz as usize)
        .and_then(|n| n.checked_mul(ny as usize))
        .and_then(|n| n.checked_mul(nx as usize))
        .ok_or_else(|| {
            CoreError::InvalidSpec(format!("ImageCubeLayer: dims {:?} overflow usize", c.dims))
        })?;
    if c.data.len() != total {
        return Err(CoreError::DataLengthMismatch(format!(
            "ImageCubeLayer: data length ({}) != nt*nz*ny*nx ({total})",
            c.data.len()
        )));
    }
    super::layer::validate_extent(c.extent, "ImageCubeLayer")?;
    c.map.validate("ImageCubeLayer")?;
    let axis_dim = match c.view.axis {
        SliceAxis::X => nx,
        SliceAxis::Y => ny,
        SliceAxis::Z => nz,
    };
    if c.view.time >= nt || c.view.index >= axis_dim {
        return Err(CoreError::InvalidSpec(format!(
            "ImageCubeLayer: view {:?} out of range for dims {:?}",
            c.view, c.dims
        )));
    }
    Ok(())
}
