//! High-level Rust facade entrypoints for attaching [`LayerSpec`] primitives and
//! [`Scene3DOptions`] onto [`AxesHandle`].

use crate::{AxesHandle, PlotatoError};
use plotato_core::SeriesSpec;

pub use plotato_core::{
    FixedPointJob, Frame3D, ImageCubeLayer, IsosurfaceLayer, LayerColor, LayerCommon, LayerSpec,
    Lighting, MeshLayer, PointBinner, PointsLayer, RasterPolicy, ScalarGrid3, ScalarMap,
    Scene3DOptions, SceneContent, SceneLines, SceneMesh, ScenePoints, SceneVolume, Shading,
    SliceAxis, SliceView, TRANSFER_TABLE_LEN, TransferTable, VolumeLayer, VolumeMode, WireStyle,
};

impl AxesHandle<'_> {
    /// Validate and attach a [`LayerSpec`] (mesh, points, volume, isosurface, or image cube)
    /// to this axes.
    ///
    /// # Arguments
    /// - `layer`: Validated [`LayerSpec`] variant to append onto the target axes.
    ///
    /// # Examples
    /// ```no_run
    /// use std::sync::Arc;
    /// use plotato::layers::{LayerColor, LayerCommon, LayerSpec, MeshLayer, Shading};
    /// use plotato::{Color, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let mesh = LayerSpec::Mesh(MeshLayer {
    ///     positions: Arc::from([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]),
    ///     indices: Arc::from([[0, 1, 2]]),
    ///     normals: None,
    ///     color: LayerColor::Solid { color: Color::from_rgba8(59, 130, 246, 255) },
    ///     shading: Shading::Smooth,
    ///     wireframe: None,
    ///     common: LayerCommon::default(),
    /// });
    /// fig.axes(0).add_layer(mesh).unwrap();
    /// ```
    pub fn add_layer(&mut self, layer: LayerSpec) -> Result<&mut Self, PlotatoError> {
        layer.validate()?;
        self.spec_mut()
            .series
            .push(SeriesSpec::Layer(Box::new(layer)));
        Ok(self)
    }

    /// Decode a [`LayerSpec`] from JSON metadata plus named binary buffers (avoiding JSON
    /// serialization of large numeric arrays) and attach it to this axes.
    ///
    /// # Arguments
    /// - `meta_json`: UTF-8 JSON object containing layer metadata and `"kind"` discriminator.
    /// - `buffers`: Slice of `(name, little_endian_bytes)` pairs holding binary array payloads.
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// let voxels: Vec<u8> = [0.0_f32, 0.2, 0.4, 0.6, 0.8, 1.0, 0.5, 0.3]
    ///     .into_iter()
    ///     .flat_map(f32::to_le_bytes)
    ///     .collect();
    /// fig.axes(0)
    ///     .add_layer_buffers(
    ///         r#"{"kind":"volume","dims":[2,2,2],"extent":[0,1,0,1,0,1]}"#,
    ///         &[("values", &voxels)],
    ///     )
    ///     .unwrap();
    /// ```
    pub fn add_layer_buffers(
        &mut self,
        meta_json: &str,
        buffers: &[(&str, &[u8])],
    ) -> Result<&mut Self, PlotatoError> {
        let layer = LayerSpec::from_meta_and_buffers(meta_json, buffers)?;
        self.spec_mut()
            .series
            .push(SeriesSpec::Layer(Box::new(layer)));
        Ok(self)
    }

    /// Configure 3D layer lighting and static export rasterization options on this axes.
    ///
    /// # Arguments
    /// - `options`: [`Scene3DOptions`] specifying `raster_dpi`, `rasterize`, triangle budget, and studio lighting.
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::layers::{RasterPolicy, Scene3DOptions};
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// let opts = Scene3DOptions {
    ///     raster_dpi: 600.0,
    ///     rasterize: RasterPolicy::Auto,
    ///     ..Scene3DOptions::default()
    /// };
    /// fig.axes(0).scene3d_options(opts).unwrap();
    /// ```
    pub fn scene3d_options(&mut self, options: Scene3DOptions) -> Result<&mut Self, PlotatoError> {
        options.validate()?;
        self.spec_mut().config.scene3d = Some(options);
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subplots;
    use plotato_core::{AxesProjection, Camera3D};
    use plotato_style::Color;
    use std::sync::Arc;

    #[test]
    fn layer_buffers_and_explicit_backend_errors() {
        let pos: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]];
        let idx: [[u32; 3]; 1] = [[0, 1, 2]];
        let mut pos_bytes = Vec::new();
        for [x, y, z] in pos {
            pos_bytes.extend_from_slice(&x.to_le_bytes());
            pos_bytes.extend_from_slice(&y.to_le_bytes());
            pos_bytes.extend_from_slice(&z.to_le_bytes());
        }
        let mut idx_bytes = Vec::new();
        for [a, b, c] in idx {
            idx_bytes.extend_from_slice(&a.to_le_bytes());
            idx_bytes.extend_from_slice(&b.to_le_bytes());
            idx_bytes.extend_from_slice(&c.to_le_bytes());
        }

        let mut fig = subplots(1, 1);
        fig.spec_mut().axes[0].projection = AxesProjection::ThreeD(Camera3D::default());
        fig.axes(0)
            .add_layer_buffers(
                r##"{"kind":"mesh","color":"#3b82f6","common":{"label":"tri"}}"##,
                &[("positions", &pos_bytes), ("indices", &idx_bytes)],
            )
            .unwrap()
            .scene3d_options(Scene3DOptions::default())
            .unwrap();

        let svg_err = fig.to_svg().unwrap_err().to_string();
        assert!(
            svg_err.contains("mesh") && svg_err.contains("svg"),
            "svg_err={svg_err}"
        );

        let pdf_err = fig.to_pdf().unwrap_err().to_string();
        assert!(
            pdf_err.contains("mesh") && pdf_err.contains("pdf"),
            "pdf_err={pdf_err}"
        );

        let png_err = fig.to_png_cpu(96.0).unwrap_err().to_string();
        assert!(png_err.contains("mesh"), "png_err={png_err}");

        let html_err = fig.to_html().unwrap_err().to_string();
        assert!(html_err.contains("mesh"), "html_err={html_err}");

        // 2D axes with a cube layer also fails explicitly rather than silently dropping.
        let mut fig2d = subplots(1, 1);
        fig2d
            .axes(0)
            .add_layer(LayerSpec::Cube(ImageCubeLayer {
                data: Arc::from(vec![1.0_f32; 8]),
                dims: [1, 2, 2, 2],
                extent: [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                view: SliceView::default(),
                map: ScalarMap::default(),
                interpolation: plotato_core::Interpolation::Bilinear,
                common: LayerCommon {
                    label: Some("cube".into()),
                    alpha: 1.0,
                    zorder: 0,
                },
            }))
            .unwrap();
        let svg2d_err = fig2d.to_svg().unwrap_err().to_string();
        assert!(
            svg2d_err.contains("cube") && svg2d_err.contains("svg"),
            "svg2d_err={svg2d_err}"
        );

        // Verify direct MeshLayer solid color helper compiles and attaches cleanly.
        let mut fig_direct = subplots(1, 1);
        fig_direct
            .axes(0)
            .add_layer(LayerSpec::Mesh(MeshLayer {
                positions: Arc::from(pos),
                indices: Arc::from(idx),
                normals: None,
                color: LayerColor::Solid {
                    color: Color::BLACK,
                },
                shading: Shading::Smooth,
                wireframe: None,
                common: LayerCommon::default(),
            }))
            .unwrap();
        assert_eq!(fig_direct.spec().axes[0].series.len(), 1);
    }
}
