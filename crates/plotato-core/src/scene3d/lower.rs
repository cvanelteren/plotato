//! Single geometry lowering entrypoint (`scene3d::lower`) and generic binary-buffer decoder.

use crate::CoreError;
use crate::scene3d::content::{SceneContent, SceneLines, SceneMesh, ScenePoints, SceneVolume};
use crate::scene3d::frame::Frame3D;
use crate::scene3d::transfer::TransferTable;
use crate::spec::{
    FigureSpec, ImageCubeLayer, Interpolation, IsosurfaceLayer, LayerColor, LayerCommon, LayerSpec,
    MeshLayer, PointsLayer, ScalarGrid3, ScalarMap, Shading, SliceView, VolumeLayer, VolumeMode,
    WireStyle,
};
use glam::Vec3;
use plotato_style::Color;
use std::collections::HashSet;
use std::sync::Arc;

/// Lower a single [`LayerSpec`] into backend-agnostic [`SceneContent`] primitives.
///
/// This is the single exhaustive match on [`LayerSpec`] kinds that produces 3D geometry.
pub fn lower_layer(
    spec: &FigureSpec,
    layer: &LayerSpec,
    frame: &Frame3D,
) -> Result<SceneContent, CoreError> {
    layer.validate()?;
    match layer {
        LayerSpec::Mesh(m) => lower_mesh(spec, m, frame),
        LayerSpec::Points(p) => lower_points(spec, p, frame),
        LayerSpec::Volume(v) => lower_volume(spec, v, frame),
        LayerSpec::Isosurface(iso) => crate::isosurface::extract_isosurface(spec, iso, frame),
        LayerSpec::Cube(cube) => crate::cube::lower_cube_slice(spec, cube, frame),
    }
}

/// Lower a slice of [`LayerSpec`] references into one combined [`SceneContent`].
pub fn lower_layers(
    spec: &FigureSpec,
    layers: &[&LayerSpec],
    frame: &Frame3D,
) -> Result<SceneContent, CoreError> {
    let mut combined = SceneContent::default();
    for layer in layers {
        combined.extend(lower_layer(spec, layer, frame)?);
    }
    Ok(combined)
}

fn lower_mesh(
    spec: &FigureSpec,
    m: &MeshLayer,
    frame: &Frame3D,
) -> Result<SceneContent, CoreError> {
    let n = m.positions.len();
    let mut unit_positions = Vec::with_capacity(n);
    let mut valid_mask = Vec::with_capacity(n);
    for &[x, y, z] in m.positions.iter() {
        if let Some(u) = frame.to_unit([f64::from(x), f64::from(y), f64::from(z)]) {
            unit_positions.push(u.to_array());
            valid_mask.push(true);
        } else {
            unit_positions.push([0.0, 0.0, 0.0]);
            valid_mask.push(false);
        }
    }

    let mut indices = Vec::with_capacity(m.indices.len());
    for &[a, b, c] in m.indices.iter() {
        if valid_mask[a as usize] && valid_mask[b as usize] && valid_mask[c as usize] {
            indices.push([a, b, c]);
        }
    }

    let normals = if let Some(src_norms) = &m.normals
        && frame.is_linear()
    {
        src_norms
            .iter()
            .map(|&nrm| frame.normal_to_unit(Vec3::from_array(nrm)).to_array())
            .collect()
    } else {
        compute_area_weighted_normals(&unit_positions, &indices)
    };

    let colors = resolve_layer_colors(spec, &m.color, n, m.common.alpha)?;
    let translucent = colors.iter().any(|c| c[3] < 255);
    let content_key = hash_mesh_bytes(&m.positions, &m.indices);

    let mut out = SceneContent::default();
    if let Some(wire) = m.wireframe {
        let mut seen_edges: HashSet<(u32, u32)> = HashSet::with_capacity(indices.len() * 2);
        let mut segments = Vec::new();
        for &[a, b, c] in &indices {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let edge = if u < v { (u, v) } else { (v, u) };
                if seen_edges.insert(edge) {
                    segments.push([unit_positions[u as usize], unit_positions[v as usize]]);
                }
            }
        }
        let wire_alpha = (wire.color.a * wire.alpha * m.common.alpha).clamp(0.0, 1.0);
        out.lines.push(SceneLines {
            segments,
            color: wire.color.with_alpha(wire_alpha).to_rgba8(),
            width_pt: wire.width_pt,
            content_key: content_key ^ 0x5749_5245,
        });
    }

    out.meshes.push(SceneMesh {
        positions: unit_positions,
        normals,
        colors,
        indices,
        shading: m.shading,
        translucent,
        content_key,
    });
    Ok(out)
}

fn lower_points(
    spec: &FigureSpec,
    p: &PointsLayer,
    frame: &Frame3D,
) -> Result<SceneContent, CoreError> {
    let n = p.positions.len();
    let all_colors = resolve_layer_colors(spec, &p.color, n, p.common.alpha)?;
    let mut positions = Vec::with_capacity(n);
    let mut colors = Vec::with_capacity(n);
    let mut radii_pt = Vec::with_capacity(n);
    let mut translucent = false;
    for i in 0..n {
        let [x, y, z] = p.positions[i];
        let Some(u) = frame.to_unit([f64::from(x), f64::from(y), f64::from(z)]) else {
            continue;
        };
        let c = all_colors[i];
        if c[3] < 255 {
            translucent = true;
        }
        positions.push(u.to_array());
        colors.push(c);
        radii_pt.push(p.radii_pt.as_ref().map_or(p.radius_pt, |r| r[i]));
    }
    let content_key = hash_positions_bytes(&p.positions);
    let mut out = SceneContent::default();
    out.points.push(ScenePoints {
        positions,
        colors,
        radii_pt,
        translucent,
        content_key,
    });
    Ok(out)
}

fn lower_volume(
    spec: &FigureSpec,
    v: &VolumeLayer,
    frame: &Frame3D,
) -> Result<SceneContent, CoreError> {
    let cmap = spec.resolve_colormap(&v.map.colormap)?;
    let (auto_lo, auto_hi) = v.data.finite_range().unwrap_or((0.0, 1.0));
    let vmin = v.map.vmin.unwrap_or(auto_lo);
    let vmax = v.map.vmax.unwrap_or(auto_hi);
    let step_ratio = 1.0 / f64::from(v.quality.max(0.1));
    let transfer = TransferTable::build(
        &cmap,
        &v.map.norm,
        vmin,
        vmax,
        &v.opacity,
        step_ratio,
        v.common.alpha,
    );

    let ext = v.data.extent;
    let c0 = frame.to_unit([ext[0], ext[2], ext[4]]).ok_or_else(|| {
        CoreError::InvalidSpec("VolumeLayer: extent minimum outside axis scale domain".into())
    })?;
    let c1 = frame.to_unit([ext[1], ext[3], ext[5]]).ok_or_else(|| {
        CoreError::InvalidSpec("VolumeLayer: extent maximum outside axis scale domain".into())
    })?;
    let box_min = c0.min(c1).to_array();
    let box_max = c0.max(c1).to_array();

    let mut out = SceneContent::default();
    out.volumes.push(SceneVolume {
        has_nan: v.data.has_nan(),
        content_key: v.data.content_key,
        data: v.data.clone(),
        box_min,
        box_max,
        window: (vmin, vmax),
        transfer,
        mode: v.mode,
        quality: v.quality,
        alpha: v.common.alpha,
    });
    Ok(out)
}

fn resolve_layer_colors(
    spec: &FigureSpec,
    color: &LayerColor,
    count: usize,
    layer_alpha: f32,
) -> Result<Vec<[u8; 4]>, CoreError> {
    let la = layer_alpha.clamp(0.0, 1.0);
    match color {
        LayerColor::Solid { color } => {
            let rgba = color.with_alpha((color.a * la).clamp(0.0, 1.0)).to_rgba8();
            Ok(vec![rgba; count])
        }
        LayerColor::PerVertex { colors } => Ok(colors
            .iter()
            .map(|c| c.with_alpha((c.a * la).clamp(0.0, 1.0)).to_rgba8())
            .collect()),
        LayerColor::Mapped { values, map } => {
            let cmap = spec.resolve_colormap(&map.colormap)?;
            let (mut auto_lo, mut auto_hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for &v in values.iter() {
                if v.is_finite() {
                    auto_lo = auto_lo.min(f64::from(v));
                    auto_hi = auto_hi.max(f64::from(v));
                }
            }
            if !auto_lo.is_finite() || !auto_hi.is_finite() {
                auto_lo = 0.0;
                auto_hi = 1.0;
            }
            let vmin = map.vmin.unwrap_or(auto_lo);
            let vmax = map.vmax.unwrap_or(auto_hi);
            Ok(values
                .iter()
                .map(|&v| {
                    if !v.is_finite() {
                        [0, 0, 0, 0]
                    } else {
                        let t = map.norm.normalize(f64::from(v), vmin, vmax);
                        let c = cmap.sample(t);
                        c.with_alpha((c.a * la).clamp(0.0, 1.0)).to_rgba8()
                    }
                })
                .collect())
        }
    }
}

fn compute_area_weighted_normals(positions: &[[f32; 3]], indices: &[[u32; 3]]) -> Vec<[f32; 3]> {
    let mut acc = vec![Vec3::ZERO; positions.len()];
    for &[ia, ib, ic] in indices {
        let a = Vec3::from_array(positions[ia as usize]);
        let b = Vec3::from_array(positions[ib as usize]);
        let c = Vec3::from_array(positions[ic as usize]);
        let fnrm = (b - a).cross(c - a);
        if fnrm.is_finite() {
            acc[ia as usize] += fnrm;
            acc[ib as usize] += fnrm;
            acc[ic as usize] += fnrm;
        }
    }
    acc.into_iter()
        .map(|n| {
            let len = n.length();
            if len.is_finite() && len > 1e-12 {
                (n / len).to_array()
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect()
}

fn hash_positions_bytes(pts: &[[f32; 3]]) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    let mut h = FNV_OFFSET;
    for &[x, y, z] in pts {
        h = (h ^ u64::from(x.to_bits())).wrapping_mul(FNV_PRIME);
        h = (h ^ u64::from(y.to_bits())).wrapping_mul(FNV_PRIME);
        h = (h ^ u64::from(z.to_bits())).wrapping_mul(FNV_PRIME);
    }
    h
}

fn hash_mesh_bytes(pts: &[[f32; 3]], indices: &[[u32; 3]]) -> u64 {
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    let mut h = hash_positions_bytes(pts);
    for &[a, b, c] in indices {
        h = (h ^ u64::from(a)).wrapping_mul(FNV_PRIME);
        h = (h ^ u64::from(b)).wrapping_mul(FNV_PRIME);
        h = (h ^ u64::from(c)).wrapping_mul(FNV_PRIME);
    }
    h
}

/// Decode a [`LayerSpec`] from JSON metadata plus named raw little-endian byte buffers.
///
/// Large numeric arrays cross FFI and Python bindings through `buffers` and never pass through JSON.
pub fn decode_layer_from_buffers(
    meta_json: &str,
    buffers: &[(&str, &[u8])],
) -> Result<LayerSpec, CoreError> {
    let raw: serde_json::Value = serde_json::from_str(meta_json)?;
    let obj = raw.as_object().ok_or_else(|| {
        CoreError::InvalidSpec("add_layer: meta_json must be a JSON object".into())
    })?;
    let kind = obj
        .get("kind")
        .and_then(|v| v.as_str())
        .ok_or_else(|| CoreError::InvalidSpec("add_layer: meta_json missing string 'kind'".into()))?
        .trim()
        .to_ascii_lowercase();

    let common: LayerCommon = parse_opt_field(obj, "common")?.unwrap_or_default();
    let find_buf =
        |name: &str| -> Option<&[u8]> { buffers.iter().find(|(k, _)| *k == name).map(|(_, b)| *b) };

    let layer = match kind.as_str() {
        "mesh" => {
            let positions = decode_f32x3_buf(
                find_buf("positions").ok_or_else(|| {
                    CoreError::InvalidSpec("mesh layer missing 'positions' buffer".into())
                })?,
                "positions",
            )?;
            let indices = decode_u32x3_buf(
                find_buf("indices").ok_or_else(|| {
                    CoreError::InvalidSpec("mesh layer missing 'indices' buffer".into())
                })?,
                "indices",
            )?;
            let normals = find_buf("normals")
                .map(|b| decode_f32x3_buf(b, "normals"))
                .transpose()?;
            let color = decode_layer_color(obj, &find_buf)?;
            let shading: Shading = parse_opt_field(obj, "shading")?.unwrap_or_default();
            let wireframe: Option<WireStyle> = parse_opt_field(obj, "wireframe")?;
            LayerSpec::Mesh(MeshLayer {
                positions,
                indices,
                normals,
                color,
                shading,
                wireframe,
                common,
            })
        }
        "points" => {
            let positions = decode_f32x3_buf(
                find_buf("positions").ok_or_else(|| {
                    CoreError::InvalidSpec("points layer missing 'positions' buffer".into())
                })?,
                "positions",
            )?;
            let color = decode_layer_color(obj, &find_buf)?;
            let radius_pt: f32 = parse_opt_field(obj, "radius_pt")?.unwrap_or(3.0);
            let radii_pt = find_buf("radii_pt")
                .map(|b| decode_f32_buf(b, "radii_pt"))
                .transpose()?;
            LayerSpec::Points(PointsLayer {
                positions,
                color,
                radius_pt,
                radii_pt,
                common,
            })
        }
        "volume" | "volume3d" => {
            let bytes = find_buf("values")
                .or_else(|| find_buf("data"))
                .ok_or_else(|| {
                    CoreError::InvalidSpec("volume layer missing 'values' or 'data' buffer".into())
                })?;
            let values = decode_f32_buf(bytes, "values")?;
            let dims: [u32; 3] = parse_req_field(obj, "dims")?;
            let extent: [f64; 6] = parse_req_field(obj, "extent")?;
            let map: ScalarMap = parse_opt_field(obj, "map")?.unwrap_or_default();
            let opacity: Vec<[f64; 2]> =
                parse_opt_field(obj, "opacity")?.unwrap_or_else(|| vec![[0.0, 0.0], [1.0, 1.0]]);
            let mode: VolumeMode = parse_opt_field(obj, "mode")?.unwrap_or_default();
            let quality: f32 = parse_opt_field(obj, "quality")?.unwrap_or(2.0);
            LayerSpec::Volume(VolumeLayer {
                data: ScalarGrid3::new(values, dims, extent),
                map,
                opacity,
                mode,
                quality,
                common,
            })
        }
        "isosurface" | "isosurface3d" => {
            let bytes = find_buf("values")
                .or_else(|| find_buf("data"))
                .ok_or_else(|| {
                    CoreError::InvalidSpec(
                        "isosurface layer missing 'values' or 'data' buffer".into(),
                    )
                })?;
            let values = decode_f32_buf(bytes, "values")?;
            let dims: [u32; 3] = parse_req_field(obj, "dims")?;
            let extent: [f64; 6] = parse_req_field(obj, "extent")?;
            let levels: Vec<f64> = parse_req_field(obj, "levels")?;
            let color = decode_layer_color(obj, &find_buf)?;
            let shading: Shading = parse_opt_field(obj, "shading")?.unwrap_or_default();
            LayerSpec::Isosurface(IsosurfaceLayer {
                data: ScalarGrid3::new(values, dims, extent),
                levels,
                color,
                shading,
                common,
            })
        }
        "cube" | "image_cube" => {
            let bytes = find_buf("data")
                .or_else(|| find_buf("values"))
                .ok_or_else(|| {
                    CoreError::InvalidSpec("cube layer missing 'data' or 'values' buffer".into())
                })?;
            let data = decode_f32_buf(bytes, "data")?;
            let dims: [u32; 4] = parse_req_field(obj, "dims")?;
            let extent: [f64; 6] = parse_req_field(obj, "extent")?;
            let view: SliceView = parse_opt_field(obj, "view")?.unwrap_or_default();
            let map: ScalarMap = parse_opt_field(obj, "map")?.unwrap_or_default();
            let interpolation: Interpolation =
                parse_opt_field(obj, "interpolation")?.unwrap_or(Interpolation::Bilinear);
            LayerSpec::Cube(ImageCubeLayer {
                data,
                dims,
                extent,
                view,
                map,
                interpolation,
                common,
            })
        }
        other => {
            return Err(CoreError::InvalidSpec(format!(
                "add_layer: unknown layer kind '{other}'"
            )));
        }
    };

    layer.validate()?;
    Ok(layer)
}

fn parse_opt_field<T: serde::de::DeserializeOwned>(
    obj: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Result<Option<T>, CoreError> {
    match obj.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(v) => serde_json::from_value(v.clone())
            .map(Some)
            .map_err(|e| CoreError::InvalidSpec(format!("add_layer: invalid '{key}': {e}"))),
    }
}

fn parse_req_field<T: serde::de::DeserializeOwned>(
    obj: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Result<T, CoreError> {
    let v = obj
        .get(key)
        .ok_or_else(|| CoreError::InvalidSpec(format!("add_layer: missing required '{key}'")))?;
    serde_json::from_value(v.clone())
        .map_err(|e| CoreError::InvalidSpec(format!("add_layer: invalid '{key}': {e}")))
}

fn decode_f32_buf(bytes: &[u8], name: &str) -> Result<Arc<[f32]>, CoreError> {
    if !bytes.len().is_multiple_of(4) {
        return Err(CoreError::InvalidSpec(format!(
            "add_layer: buffer '{name}' byte length {} is not a multiple of 4",
            bytes.len()
        )));
    }
    Ok(Arc::from(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect::<Vec<_>>(),
    ))
}

fn decode_f32x3_buf(bytes: &[u8], name: &str) -> Result<Arc<[[f32; 3]]>, CoreError> {
    if !bytes.len().is_multiple_of(12) {
        return Err(CoreError::InvalidSpec(format!(
            "add_layer: buffer '{name}' byte length {} is not a multiple of 12",
            bytes.len()
        )));
    }
    Ok(Arc::from(
        bytes
            .as_chunks::<12>()
            .0
            .iter()
            .map(|c| {
                [
                    f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                    f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                    f32::from_le_bytes([c[8], c[9], c[10], c[11]]),
                ]
            })
            .collect::<Vec<_>>(),
    ))
}

fn decode_u32x3_buf(bytes: &[u8], name: &str) -> Result<Arc<[[u32; 3]]>, CoreError> {
    if !bytes.len().is_multiple_of(12) {
        return Err(CoreError::InvalidSpec(format!(
            "add_layer: buffer '{name}' byte length {} is not a multiple of 12",
            bytes.len()
        )));
    }
    Ok(Arc::from(
        bytes
            .as_chunks::<12>()
            .0
            .iter()
            .map(|c| {
                [
                    u32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                    u32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                    u32::from_le_bytes([c[8], c[9], c[10], c[11]]),
                ]
            })
            .collect::<Vec<_>>(),
    ))
}

fn decode_layer_color<'a>(
    obj: &serde_json::Map<String, serde_json::Value>,
    find_buf: &impl Fn(&str) -> Option<&'a [u8]>,
) -> Result<LayerColor, CoreError> {
    if let Some(raw_rgba) = find_buf("colors").or_else(|| find_buf("colors_rgba8")) {
        if !raw_rgba.len().is_multiple_of(4) {
            return Err(CoreError::InvalidSpec(format!(
                "add_layer: colors buffer length {} is not a multiple of 4",
                raw_rgba.len()
            )));
        }
        return Ok(LayerColor::PerVertex {
            colors: Arc::from(
                raw_rgba
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| Color::from_rgba8(c[0], c[1], c[2], c[3]))
                    .collect::<Vec<_>>(),
            ),
        });
    }
    if let Some(raw_f32) = find_buf("colors_rgba32f") {
        if !raw_f32.len().is_multiple_of(16) {
            return Err(CoreError::InvalidSpec(format!(
                "add_layer: colors_rgba32f buffer length {} is not a multiple of 16",
                raw_f32.len()
            )));
        }
        return Ok(LayerColor::PerVertex {
            colors: Arc::from(
                raw_f32
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .map(|c| {
                        Color::rgba(
                            f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                            f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                            f32::from_le_bytes([c[8], c[9], c[10], c[11]]),
                            f32::from_le_bytes([c[12], c[13], c[14], c[15]]),
                        )
                    })
                    .collect::<Vec<_>>(),
            ),
        });
    }
    if let Some(val_bytes) = find_buf("color_values") {
        let values = decode_f32_buf(val_bytes, "color_values")?;
        let map: ScalarMap = parse_opt_field(obj, "map")?.unwrap_or_default();
        return Ok(LayerColor::Mapped { values, map });
    }
    if let Some(color_val) = obj.get("color") {
        if let Ok(lc) = serde_json::from_value::<LayerColor>(color_val.clone()) {
            return Ok(lc);
        }
        if let Ok(c) = serde_json::from_value::<Color>(color_val.clone()) {
            return Ok(LayerColor::Solid { color: c });
        }
        if let Some(s) = color_val.as_str() {
            return Ok(LayerColor::Solid {
                color: plotato_style::parse_color(s)?,
            });
        }
        return Err(CoreError::InvalidSpec(
            "add_layer: invalid 'color' specification".into(),
        ));
    }
    if let Some(map) = parse_opt_field::<ScalarMap>(obj, "map")? {
        return Ok(LayerColor::Mapped {
            values: Arc::from(Vec::new()),
            map,
        });
    }
    Ok(LayerColor::Solid {
        color: Color::from_rgba8(0x3b, 0x82, 0xf6, 255),
    })
}
