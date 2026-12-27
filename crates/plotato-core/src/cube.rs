//! 4D `[t, z, y, x]` image cube slice extraction, static `SeriesSpec::Image` conversion,
//! and 3D textured quad lowering into [`SceneContent`].

use crate::CoreError;
use crate::scene3d::{Frame3D, SceneContent, SceneMesh};
use crate::spec::{FigureSpec, ImageCubeLayer, Interpolation, SeriesSpec, Shading, SliceAxis};
use glam::Vec3;

/// Extracted 2D scalar plane from an [`ImageCubeLayer`].
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedSlice {
    /// Flattened row-major scalar values of length `nrows * ncols`.
    ///
    /// Row `0` corresponds to the lower bound of the vertical plane axis (`origin_lower = true`).
    pub values: Vec<f64>,
    /// Number of rows in the extracted slice.
    pub nrows: usize,
    /// Number of columns in the extracted slice.
    pub ncols: usize,
    /// 2D display extent `[xmin, xmax, ymin, ymax]` in plane coordinates.
    pub extent: [f64; 4],
}

/// Validate dimensions, payload length, finite extent ordering, and active view indices.
fn validate_cube_layout(layer: &ImageCubeLayer) -> Result<(usize, usize, usize, usize), CoreError> {
    let [nt, nz, ny, nx] = layer.dims;
    if nt == 0 || nz == 0 || ny == 0 || nx == 0 {
        return Err(CoreError::InvalidSpec(format!(
            "ImageCubeLayer: dims {:?} must all be non-zero",
            layer.dims
        )));
    }
    let expected = (nt as usize)
        .checked_mul(nz as usize)
        .and_then(|v| v.checked_mul(ny as usize))
        .and_then(|v| v.checked_mul(nx as usize))
        .ok_or_else(|| {
            CoreError::InvalidSpec(format!(
                "ImageCubeLayer: dims {:?} overflow usize",
                layer.dims
            ))
        })?;
    if layer.data.len() != expected {
        return Err(CoreError::DataLengthMismatch(format!(
            "ImageCubeLayer: data length ({}) != nt*nz*ny*nx ({expected})",
            layer.data.len()
        )));
    }
    let ext = layer.extent;
    if ext.iter().any(|v| !v.is_finite())
        || ext[0] >= ext[1]
        || ext[2] >= ext[3]
        || ext[4] >= ext[5]
    {
        return Err(CoreError::InvalidSpec(format!(
            "ImageCubeLayer: extent {ext:?} must be finite with min < max on every axis"
        )));
    }
    if layer.view.time >= nt {
        return Err(CoreError::InvalidSpec(format!(
            "ImageCubeLayer: view.time ({}) >= nt ({nt})",
            layer.view.time
        )));
    }
    let axis_len = match layer.view.axis {
        SliceAxis::X => nx,
        SliceAxis::Y => ny,
        SliceAxis::Z => nz,
    };
    if layer.view.index >= axis_len {
        return Err(CoreError::InvalidSpec(format!(
            "ImageCubeLayer: view.index ({}) >= axis length ({axis_len}) for {:?}",
            layer.view.index, layer.view.axis
        )));
    }
    Ok((nt as usize, nz as usize, ny as usize, nx as usize))
}

/// Compute the finite `(min, max)` scalar range across the entire 4D `[t, z, y, x]` cube.
///
/// Using whole-cube limits keeps colors directly comparable while scrubbing through slices or time.
pub fn cube_finite_range(layer: &ImageCubeLayer) -> Option<(f64, f64)> {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in layer.data.iter() {
        if v.is_finite() {
            let vf = f64::from(v);
            if vf < lo {
                lo = vf;
            }
            if vf > hi {
                hi = vf;
            }
        }
    }
    (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
}

/// Resolve the effective `(vmin, vmax)` scalar window for `layer`.
///
/// When `vmin` or `vmax` is unset on `layer.map`, the missing bound is computed across the
/// whole 4D cube rather than only the currently visible slice.
pub fn cube_resolved_limits(layer: &ImageCubeLayer) -> (f64, f64) {
    match (layer.map.vmin, layer.map.vmax) {
        (Some(lo), Some(hi)) => (lo, hi),
        (lo_opt, hi_opt) => {
            let (auto_lo, auto_hi) = cube_finite_range(layer).unwrap_or((0.0, 1.0));
            (lo_opt.unwrap_or(auto_lo), hi_opt.unwrap_or(auto_hi))
        }
    }
}

/// Extract the currently selected 2D slice plane as `f32` values alongside `(nrows, ncols, extent)`.
///
/// Row `0` corresponds to the lower bound of the vertical plane axis (`origin_lower = true`).
pub fn extract_cube_slice_f32(
    layer: &ImageCubeLayer,
) -> Result<(Vec<f32>, usize, usize, [f64; 4]), CoreError> {
    let (_nt, nz, ny, nx) = validate_cube_layout(layer)?;
    let t = layer.view.time as usize;
    let idx = layer.view.index as usize;
    let t_base = t * nz * ny * nx;
    let ext = layer.extent;

    match layer.view.axis {
        SliceAxis::Z => {
            let z_base = t_base + idx * ny * nx;
            let mut out = Vec::with_capacity(ny * nx);
            out.extend_from_slice(&layer.data[z_base..z_base + ny * nx]);
            Ok((out, ny, nx, [ext[0], ext[1], ext[2], ext[3]]))
        }
        SliceAxis::Y => {
            let mut out = Vec::with_capacity(nz * nx);
            for z in 0..nz {
                let row_base = t_base + (z * ny + idx) * nx;
                out.extend_from_slice(&layer.data[row_base..row_base + nx]);
            }
            Ok((out, nz, nx, [ext[0], ext[1], ext[4], ext[5]]))
        }
        SliceAxis::X => {
            let mut out = Vec::with_capacity(nz * ny);
            for z in 0..nz {
                let z_base = t_base + z * ny * nx;
                for y in 0..ny {
                    out.push(layer.data[z_base + y * nx + idx]);
                }
            }
            Ok((out, nz, ny, [ext[2], ext[3], ext[4], ext[5]]))
        }
    }
}

/// Extract the currently selected 2D slice plane from an [`ImageCubeLayer`].
pub fn extract_cube_slice(layer: &ImageCubeLayer) -> Result<ExtractedSlice, CoreError> {
    let (vals_f32, nrows, ncols, extent) = extract_cube_slice_f32(layer)?;
    let values = vals_f32.into_iter().map(f64::from).collect();
    Ok(ExtractedSlice {
        values,
        nrows,
        ncols,
        extent,
    })
}

/// Convert the currently selected 2D slice of `layer` into a [`SeriesSpec::Image`] for static
/// export, preserving whole-cube auto `vmin`/`vmax` limits across slices.
pub fn cube_slice_to_image_series(layer: &ImageCubeLayer) -> Result<SeriesSpec, CoreError> {
    let slice = extract_cube_slice(layer)?;
    let (vmin, vmax) = cube_resolved_limits(layer);
    Ok(SeriesSpec::Image {
        data: slice.values,
        nrows: slice.nrows,
        ncols: slice.ncols,
        extent: Some(slice.extent),
        colormap: layer.map.colormap.clone(),
        vmin: Some(vmin),
        vmax: Some(vmax),
        origin_lower: true,
        interpolation: layer.interpolation,
        alpha: layer.common.alpha,
        label: layer.common.label.clone(),
        zorder: layer.common.zorder,
    })
}

/// Lower an [`ImageCubeLayer`] slice into a textured 3D quad [`SceneMesh`] inside [`SceneContent`]
/// so slices can intersect volumes and isosurfaces in 3D axes.
pub fn lower_cube_slice(
    spec: &FigureSpec,
    layer: &ImageCubeLayer,
    frame: &Frame3D,
) -> Result<SceneContent, CoreError> {
    let (vals, nrows, ncols, plane_ext) = extract_cube_slice_f32(layer)?;
    let cmap = spec.resolve_colormap(&layer.map.colormap)?;
    let (vmin, vmax) = cube_resolved_limits(layer);
    let alpha = layer.common.alpha.clamp(0.0, 1.0);

    let [_nt, nz, ny, nx] = layer.dims;
    let ext = layer.extent;
    let (fixed_coord, raw_normal) = match layer.view.axis {
        SliceAxis::Z => {
            let z =
                ext[4] + (f64::from(layer.view.index) + 0.5) / f64::from(nz) * (ext[5] - ext[4]);
            (z, Vec3::Z)
        }
        SliceAxis::Y => {
            let y =
                ext[2] + (f64::from(layer.view.index) + 0.5) / f64::from(ny) * (ext[3] - ext[2]);
            (y, Vec3::Y)
        }
        SliceAxis::X => {
            let x =
                ext[0] + (f64::from(layer.view.index) + 0.5) / f64::from(nx) * (ext[1] - ext[0]);
            (x, Vec3::X)
        }
    };

    let to_data_3d = |u: f64, v: f64| -> [f64; 3] {
        match layer.view.axis {
            SliceAxis::Z => [u, v, fixed_coord],
            SliceAxis::Y => [u, fixed_coord, v],
            SliceAxis::X => [fixed_coord, u, v],
        }
    };

    let sample_rgba = |val: f32| -> [u8; 4] {
        if !val.is_finite() {
            return [0, 0, 0, 0];
        }
        let t = layer.map.norm.normalize(f64::from(val), vmin, vmax);
        let c = cmap.sample(t);
        c.with_alpha((c.a * alpha).clamp(0.0, 1.0)).to_rgba8()
    };

    let unit_normal = frame.normal_to_unit(raw_normal).to_array();
    let [u_min, u_max, v_min, v_max] = plane_ext;
    let du = (u_max - u_min) / (ncols as f64);
    let dv = (v_max - v_min) / (nrows as f64);

    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut colors: Vec<[u8; 4]> = Vec::new();
    let mut indices: Vec<[u32; 3]> = Vec::new();

    if layer.interpolation == Interpolation::Bilinear && nrows >= 2 && ncols >= 2 {
        positions.reserve(nrows * ncols);
        normals.reserve(nrows * ncols);
        colors.reserve(nrows * ncols);
        indices.reserve(2 * (nrows - 1) * (ncols - 1));

        let mut valid = vec![false; nrows * ncols];
        for r in 0..nrows {
            let v = v_min + (r as f64 / (nrows - 1) as f64) * (v_max - v_min);
            for c in 0..ncols {
                let u = u_min + (c as f64 / (ncols - 1) as f64) * (u_max - u_min);
                let cell_idx = r * ncols + c;
                let val = vals[cell_idx];
                if let Some(p) = frame.to_unit(to_data_3d(u, v)) {
                    positions.push(p.to_array());
                    normals.push(unit_normal);
                    colors.push(sample_rgba(val));
                    valid[cell_idx] = val.is_finite();
                } else {
                    positions.push([0.0, 0.0, 0.0]);
                    normals.push(unit_normal);
                    colors.push([0, 0, 0, 0]);
                    valid[cell_idx] = false;
                }
            }
        }
        for r in 0..(nrows - 1) {
            for c in 0..(ncols - 1) {
                let i00 = r * ncols + c;
                let i10 = r * ncols + (c + 1);
                let i01 = (r + 1) * ncols + c;
                let i11 = (r + 1) * ncols + (c + 1);
                if valid[i00] && valid[i10] && valid[i11] {
                    indices.push([i00 as u32, i10 as u32, i11 as u32]);
                }
                if valid[i00] && valid[i11] && valid[i01] {
                    indices.push([i00 as u32, i11 as u32, i01 as u32]);
                }
            }
        }
    } else {
        positions.reserve(nrows * ncols * 4);
        normals.reserve(nrows * ncols * 4);
        colors.reserve(nrows * ncols * 4);
        indices.reserve(nrows * ncols * 2);

        for r in 0..nrows {
            let v0 = v_min + (r as f64) * dv;
            let v1 = v_min + ((r + 1) as f64) * dv;
            for c in 0..ncols {
                let val = vals[r * ncols + c];
                if !val.is_finite() {
                    continue;
                }
                let u0 = u_min + (c as f64) * du;
                let u1 = u_min + ((c + 1) as f64) * du;
                let (Some(p00), Some(p10), Some(p11), Some(p01)) = (
                    frame.to_unit(to_data_3d(u0, v0)),
                    frame.to_unit(to_data_3d(u1, v0)),
                    frame.to_unit(to_data_3d(u1, v1)),
                    frame.to_unit(to_data_3d(u0, v1)),
                ) else {
                    continue;
                };
                let rgba = sample_rgba(val);
                let base = positions.len() as u32;
                positions.extend_from_slice(&[
                    p00.to_array(),
                    p10.to_array(),
                    p11.to_array(),
                    p01.to_array(),
                ]);
                normals.extend_from_slice(&[unit_normal; 4]);
                colors.extend_from_slice(&[rgba; 4]);
                indices.push([base, base + 1, base + 2]);
                indices.push([base, base + 2, base + 3]);
            }
        }
    }

    let translucent = colors.iter().any(|c| c[3] < 255);
    let content_key = hash_cube_slice(layer, vmin, vmax);

    let mut out = SceneContent::default();
    out.meshes.push(SceneMesh {
        positions,
        normals,
        colors,
        indices,
        shading: Shading::Unlit,
        translucent,
        content_key,
    });
    Ok(out)
}

fn hash_cube_slice(layer: &ImageCubeLayer, vmin: f64, vmax: f64) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    let mut h = FNV_OFFSET;
    for d in layer.dims {
        h = (h ^ u64::from(d)).wrapping_mul(FNV_PRIME);
    }
    let axis_tag = match layer.view.axis {
        SliceAxis::X => 0u64,
        SliceAxis::Y => 1u64,
        SliceAxis::Z => 2u64,
    };
    h = (h ^ axis_tag).wrapping_mul(FNV_PRIME);
    h = (h ^ u64::from(layer.view.index)).wrapping_mul(FNV_PRIME);
    h = (h ^ u64::from(layer.view.time)).wrapping_mul(FNV_PRIME);
    h = (h ^ vmin.to_bits()).wrapping_mul(FNV_PRIME);
    h = (h ^ vmax.to_bits()).wrapping_mul(FNV_PRIME);
    for b in layer.map.colormap.bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(FNV_PRIME);
    }
    for e in layer.extent {
        h = (h ^ e.to_bits()).wrapping_mul(FNV_PRIME);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Camera3D;
    use crate::display_list::DisplayRect;
    use crate::scale::ScaleKind;
    use crate::spec::{LayerCommon, ScalarMap, SliceView};
    use std::sync::Arc;

    fn sample_4d_cube() -> ImageCubeLayer {
        // dims = [nt=2, nz=3, ny=4, nx=5]
        let (nt, nz, ny, nx) = (2usize, 3usize, 4usize, 5usize);
        let mut data = Vec::with_capacity(nt * nz * ny * nx);
        for t in 0..nt {
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        // Unique value encoding (t, z, y, x)
                        let v = (t * 1000 + z * 100 + y * 10 + x) as f32;
                        data.push(v);
                    }
                }
            }
        }
        ImageCubeLayer {
            data: Arc::from(data),
            dims: [nt as u32, nz as u32, ny as u32, nx as u32],
            extent: [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            view: SliceView {
                axis: SliceAxis::Z,
                index: 1,
                time: 0,
            },
            map: ScalarMap {
                colormap: "Viridis".into(),
                ..ScalarMap::default()
            },
            interpolation: Interpolation::Nearest,
            common: LayerCommon {
                label: Some("tomo".into()),
                alpha: 0.9,
                zorder: 3,
            },
        }
    }

    #[test]
    fn extract_slice_all_axes_and_time_steps() {
        let mut cube = sample_4d_cube();

        // Z slice at z=2, t=1 -> nrows=ny=4, ncols=nx=5, extent=[xmin,xmax,ymin,ymax]
        cube.view = SliceView {
            axis: SliceAxis::Z,
            index: 2,
            time: 1,
        };
        let sz = extract_cube_slice(&cube).unwrap();
        assert_eq!((sz.nrows, sz.ncols), (4, 5));
        assert_eq!(sz.extent, [10.0, 20.0, 30.0, 40.0]);
        for y in 0..4 {
            for x in 0..5 {
                assert_eq!(sz.values[y * 5 + x], (1000 + 200 + y * 10 + x) as f64);
            }
        }

        // Y slice at y=3, t=0 -> nrows=nz=3, ncols=nx=5, extent=[xmin,xmax,zmin,zmax]
        cube.view = SliceView {
            axis: SliceAxis::Y,
            index: 3,
            time: 0,
        };
        let sy = extract_cube_slice(&cube).unwrap();
        assert_eq!((sy.nrows, sy.ncols), (3, 5));
        assert_eq!(sy.extent, [10.0, 20.0, 50.0, 60.0]);
        for z in 0..3 {
            for x in 0..5 {
                assert_eq!(sy.values[z * 5 + x], (z * 100 + 30 + x) as f64);
            }
        }

        // X slice at x=4, t=1 -> nrows=nz=3, ncols=ny=4, extent=[ymin,ymax,zmin,zmax]
        cube.view = SliceView {
            axis: SliceAxis::X,
            index: 4,
            time: 1,
        };
        let sx = extract_cube_slice(&cube).unwrap();
        assert_eq!((sx.nrows, sx.ncols), (3, 4));
        assert_eq!(sx.extent, [30.0, 40.0, 50.0, 60.0]);
        for z in 0..3 {
            for y in 0..4 {
                assert_eq!(sx.values[z * 4 + y], (1000 + z * 100 + y * 10 + 4) as f64);
            }
        }
    }

    #[test]
    fn whole_cube_limits_stay_fixed_across_slices_and_image_conversion_matches() {
        let mut cube = sample_4d_cube();
        // Whole cube ranges from 0 (t=0,z=0,y=0,x=0) to 1234 (t=1,z=2,y=3,x=4).
        assert_eq!(cube_finite_range(&cube), Some((0.0, 1234.0)));

        for (axis, index, time) in [
            (SliceAxis::Z, 0, 0),
            (SliceAxis::Z, 2, 1),
            (SliceAxis::Y, 1, 0),
            (SliceAxis::X, 4, 1),
        ] {
            cube.view = SliceView { axis, index, time };
            let slice = extract_cube_slice(&cube).unwrap();
            let series = cube_slice_to_image_series(&cube).unwrap();
            let expected = SeriesSpec::Image {
                data: slice.values,
                nrows: slice.nrows,
                ncols: slice.ncols,
                extent: Some(slice.extent),
                colormap: "Viridis".into(),
                vmin: Some(0.0),
                vmax: Some(1234.0),
                origin_lower: true,
                interpolation: Interpolation::Nearest,
                alpha: 0.9,
                label: Some("tomo".into()),
                zorder: 3,
            };
            assert_eq!(series, expected);
        }

        // Explicit vmin/vmax overrides whole-cube auto bounds.
        cube.map.vmin = Some(100.0);
        cube.map.vmax = Some(900.0);
        assert_eq!(cube_resolved_limits(&cube), (100.0, 900.0));
    }

    #[test]
    fn lower_cube_slice_builds_unlit_3d_quad_for_each_axis_and_handles_nan() {
        let spec = FigureSpec::subplots(1, 1);
        let frame = Frame3D::from_axes_bounds(
            Camera3D::default(),
            DisplayRect {
                x: 0.0,
                y: 0.0,
                width: 400.0,
                height: 300.0,
            },
            (10.0, 20.0),
            (30.0, 40.0),
            (50.0, 60.0),
            [ScaleKind::Linear, ScaleKind::Linear, ScaleKind::Linear],
            false,
            false,
        );

        let mut cube = sample_4d_cube();
        for interp in [Interpolation::Nearest, Interpolation::Bilinear] {
            cube.interpolation = interp;
            for axis in [SliceAxis::X, SliceAxis::Y, SliceAxis::Z] {
                cube.view = SliceView {
                    axis,
                    index: 1,
                    time: 0,
                };
                let sc = lower_cube_slice(&spec, &cube, &frame).unwrap();
                assert_eq!(sc.meshes.len(), 1);
                let mesh = &sc.meshes[0];
                assert_eq!(mesh.shading, Shading::Unlit);
                assert!(!mesh.indices.is_empty());
                assert!(mesh.translucent); // alpha = 0.9 < 1.0
                for &[x, y, z] in &mesh.positions {
                    assert!((-0.5001..=0.5001).contains(&x));
                    assert!((-0.5001..=0.5001).contains(&y));
                    assert!((-0.5001..=0.5001).contains(&z));
                }
            }
        }

        // NaN pixel in Nearest mode is skipped cleanly.
        let mut nan_data = cube.data.to_vec();
        nan_data[0] = f32::NAN;
        cube.data = Arc::from(nan_data);
        cube.interpolation = Interpolation::Nearest;
        cube.view = SliceView {
            axis: SliceAxis::Z,
            index: 0,
            time: 0,
        };
        let sc_nan = lower_cube_slice(&spec, &cube, &frame).unwrap();
        // 4*5 = 20 cells, 1 NaN -> 19 quads -> 38 triangles.
        assert_eq!(sc_nan.meshes[0].indices.len(), 38);
    }

    #[test]
    fn cube_validation_rejects_out_of_bounds_view() {
        let mut cube = sample_4d_cube();
        cube.view.time = 2;
        assert!(extract_cube_slice(&cube).is_err());
        cube.view.time = 0;
        cube.view.axis = SliceAxis::X;
        cube.view.index = 5;
        assert!(extract_cube_slice(&cube).is_err());
    }
}
