//! Render pipeline construction for 1x and 4x MSAA `PipelineSet`s.

use super::types::{
    COLOR_FORMAT, DEPTH_FORMAT, MarkerInstance, PipelineSet, QuadVertex, Vertex2D, Vertex3D,
};

pub(super) struct PipelineBuildInputs<'a> {
    pub device: &'a wgpu::Device,
    pub layout_2d: &'a wgpu::PipelineLayout,
    pub layout_image: &'a wgpu::PipelineLayout,
    pub layout_3d: &'a wgpu::PipelineLayout,
    pub layout_globe: &'a wgpu::PipelineLayout,
    pub shader_2d: &'a wgpu::ShaderModule,
    pub shader_markers: &'a wgpu::ShaderModule,
    pub shader_image: &'a wgpu::ShaderModule,
    pub shader_3d: &'a wgpu::ShaderModule,
    pub shader_globe: &'a wgpu::ShaderModule,
}

struct Pipeline3DDesc<'a> {
    label: &'a str,
    frag_entry: &'a str,
    topology: wgpu::PrimitiveTopology,
    depth_write_enabled: bool,
    depth_compare: wgpu::CompareFunction,
    bias: wgpu::DepthBiasState,
}

pub(super) fn create_pipeline_set(
    inputs: &PipelineBuildInputs<'_>,
    sample_count: u32,
) -> PipelineSet {
    let device = inputs.device;
    let color_target = [Some(wgpu::ColorTargetState {
        format: COLOR_FORMAT,
        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
        write_mask: wgpu::ColorWrites::ALL,
    })];
    let image_color_target = [Some(wgpu::ColorTargetState {
        format: COLOR_FORMAT,
        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
        write_mask: wgpu::ColorWrites::ALL,
    })];

    let multisample = wgpu::MultisampleState {
        count: sample_count,
        mask: !0,
        alpha_to_coverage_enabled: false,
    };

    let pipeline_2d = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("plotato-2d-pipeline"),
        layout: Some(inputs.layout_2d),
        vertex: wgpu::VertexState {
            module: inputs.shader_2d,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(Vertex2D::LAYOUT)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample,
        fragment: Some(wgpu::FragmentState {
            module: inputs.shader_2d,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &color_target,
        }),
        multiview_mask: None,
        cache: None,
    });

    let pipeline_markers = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("plotato-markers-pipeline"),
        layout: Some(inputs.layout_2d),
        vertex: wgpu::VertexState {
            module: inputs.shader_markers,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(QuadVertex::LAYOUT), Some(MarkerInstance::LAYOUT)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample,
        fragment: Some(wgpu::FragmentState {
            module: inputs.shader_markers,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &color_target,
        }),
        multiview_mask: None,
        cache: None,
    });

    let solid_depth_bias = wgpu::DepthBiasState {
        constant: 2,
        slope_scale: 1.5,
        clamp: 0.0,
    };
    let translucent_depth_bias = wgpu::DepthBiasState {
        constant: 1,
        slope_scale: 1.0,
        clamp: 0.0,
    };

    let pipeline_3d_solid = create_3d_pipeline(
        device,
        inputs.layout_3d,
        inputs.shader_3d,
        &Pipeline3DDesc {
            label: "plotato-3d-solid",
            frag_entry: "fs_lit",
            topology: wgpu::PrimitiveTopology::TriangleList,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::LessEqual,
            bias: solid_depth_bias,
        },
        &color_target,
        multisample,
    );

    let pipeline_3d_translucent = create_3d_pipeline(
        device,
        inputs.layout_3d,
        inputs.shader_3d,
        &Pipeline3DDesc {
            label: "plotato-3d-translucent",
            frag_entry: "fs_lit",
            topology: wgpu::PrimitiveTopology::TriangleList,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::LessEqual,
            bias: translucent_depth_bias,
        },
        &color_target,
        multisample,
    );

    let pipeline_3d_line = create_3d_pipeline(
        device,
        inputs.layout_3d,
        inputs.shader_3d,
        &Pipeline3DDesc {
            label: "plotato-3d-line",
            frag_entry: "fs_unlit",
            topology: wgpu::PrimitiveTopology::LineList,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::LessEqual,
            bias: wgpu::DepthBiasState::default(),
        },
        &color_target,
        multisample,
    );

    let pipeline_3d_back_solid = create_3d_pipeline(
        device,
        inputs.layout_3d,
        inputs.shader_3d,
        &Pipeline3DDesc {
            label: "plotato-3d-back-solid",
            frag_entry: "fs_unlit",
            topology: wgpu::PrimitiveTopology::TriangleList,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::LessEqual,
            bias: wgpu::DepthBiasState::default(),
        },
        &color_target,
        multisample,
    );

    let pipeline_3d_back_line = create_3d_pipeline(
        device,
        inputs.layout_3d,
        inputs.shader_3d,
        &Pipeline3DDesc {
            label: "plotato-3d-back-line",
            frag_entry: "fs_unlit",
            topology: wgpu::PrimitiveTopology::LineList,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::LessEqual,
            bias: wgpu::DepthBiasState::default(),
        },
        &color_target,
        multisample,
    );

    let pipeline_globe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("plotato-globe-pipeline"),
        layout: Some(inputs.layout_globe),
        vertex: wgpu::VertexState {
            module: inputs.shader_globe,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(Vertex3D::LAYOUT)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample,
        fragment: Some(wgpu::FragmentState {
            module: inputs.shader_globe,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &color_target,
        }),
        multiview_mask: None,
        cache: None,
    });

    let pipeline_image = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("plotato-image-pipeline"),
        layout: Some(inputs.layout_image),
        vertex: wgpu::VertexState {
            module: inputs.shader_image,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample,
        fragment: Some(wgpu::FragmentState {
            module: inputs.shader_image,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &image_color_target,
        }),
        multiview_mask: None,
        cache: None,
    });

    PipelineSet {
        pipeline_2d,
        pipeline_markers,
        pipeline_image,
        pipeline_3d_solid,
        pipeline_3d_translucent,
        pipeline_3d_line,
        pipeline_3d_back_solid,
        pipeline_3d_back_line,
        pipeline_globe,
    }
}

/// Premultiply straight RGBA8 texels so GPU bilinear filtering does not bleed
/// RGB values from transparent texels (paired with `PREMULTIPLIED_ALPHA_BLENDING`).
pub(super) fn premultiply_rgba8(rgba: &[u8]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(rgba.len());
    for px in rgba.as_chunks::<4>().0 {
        let a = px[3] as u16;
        if a == 0 {
            buf.extend_from_slice(&[0, 0, 0, 0]);
        } else if a == 255 {
            buf.extend_from_slice(px);
        } else {
            buf.push(((px[0] as u16 * a + 127) / 255) as u8);
            buf.push(((px[1] as u16 * a + 127) / 255) as u8);
            buf.push(((px[2] as u16 * a + 127) / 255) as u8);
            buf.push(px[3]);
        }
    }
    buf
}

fn create_3d_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    desc: &Pipeline3DDesc<'_>,
    color_target: &[Option<wgpu::ColorTargetState>],
    multisample: wgpu::MultisampleState,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(desc.label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(Vertex3D::LAYOUT)],
        },
        primitive: wgpu::PrimitiveState {
            topology: desc.topology,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(desc.depth_write_enabled),
            depth_compare: Some(desc.depth_compare),
            stencil: wgpu::StencilState::default(),
            bias: desc.bias,
        }),
        multisample,
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(desc.frag_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: color_target,
        }),
        multiview_mask: None,
        cache: None,
    })
}
