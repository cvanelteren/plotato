//! Scene3D WGSL shader loading, naga validation, and 1x / 4x-MSAA render pipeline compilation.

use crate::context::{COLOR_FORMAT, DEPTH_FORMAT, MSAA_SAMPLE_COUNT};
use crate::scene3d_gpu::upload::{
    LineVertex, MeshColorVertex, MeshGeomVertex, PointInstance, Scene3DUniform, VolumeUniform,
};

pub(crate) const COMMON_WGSL: &str = include_str!("shaders/common.wgsl");
pub(crate) const MESH_WGSL: &str = include_str!("shaders/mesh.wgsl");
pub(crate) const POINTS_WGSL: &str = include_str!("shaders/points.wgsl");
pub(crate) const VOLUME_WGSL: &str = include_str!("shaders/volume.wgsl");

/// Build the combined WGSL source for the mesh + wireframe shader module.
pub(crate) fn mesh_shader_source() -> String {
    format!("{COMMON_WGSL}\n{MESH_WGSL}")
}

/// Build the combined WGSL source for the instanced 3D point impostor shader module.
pub(crate) fn points_shader_source() -> String {
    format!("{COMMON_WGSL}\n{POINTS_WGSL}")
}

/// Build the combined WGSL source for the volumetric raymarching shader module.
///
/// When `msaa` is `true`, the depth texture binding is specialized to `texture_depth_multisampled_2d`.
pub(crate) fn volume_shader_source(msaa: bool) -> String {
    if msaa {
        let msaa_body = VOLUME_WGSL.replace(
            "var depth_tex: texture_depth_2d;",
            "var depth_tex: texture_depth_multisampled_2d;",
        );
        format!("{COMMON_WGSL}\n{msaa_body}")
    } else {
        format!("{COMMON_WGSL}\n{VOLUME_WGSL}")
    }
}

/// Parse and validate every Scene3D WGSL shader module using `wgpu::naga` without requiring a GPU.
pub(crate) fn validate_all_wgsl() -> Result<(), String> {
    let cases: [(&str, String); 5] = [
        ("common.wgsl", COMMON_WGSL.to_string()),
        ("mesh.wgsl", mesh_shader_source()),
        ("points.wgsl", points_shader_source()),
        ("volume.wgsl (1x)", volume_shader_source(false)),
        ("volume.wgsl (msaa)", volume_shader_source(true)),
    ];
    let mut validator = wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    );
    for (name, src) in &cases {
        let module = wgpu::naga::front::wgsl::parse_str(src)
            .map_err(|e| format!("{name} parse error: {}", e.emit_to_string(src)))?;
        validator
            .validate(&module)
            .map_err(|e| format!("{name} validation error: {}", e.emit_to_string(src)))?;
    }
    Ok(())
}

/// Compiled Scene3D render pipelines for a single MSAA sample count (`1` or `4`).
pub(crate) struct Scene3DPipelineSet {
    pub mesh_smooth_opaque: wgpu::RenderPipeline,
    pub mesh_flat_opaque: wgpu::RenderPipeline,
    pub mesh_unlit_opaque: wgpu::RenderPipeline,
    pub mesh_smooth_translucent: wgpu::RenderPipeline,
    pub mesh_flat_translucent: wgpu::RenderPipeline,
    pub mesh_unlit_translucent: wgpu::RenderPipeline,
    pub wire_line: wgpu::RenderPipeline,
    pub points_opaque: wgpu::RenderPipeline,
    pub points_translucent: wgpu::RenderPipeline,
    pub volume_dvr: wgpu::RenderPipeline,
    pub volume_shaded: wgpu::RenderPipeline,
    pub volume_mip: wgpu::RenderPipeline,
}

/// Shared Scene3D bind group layouts, volume sampler, and 1x / 4x-MSAA pipelines.
pub(crate) struct Scene3DPipelineBundle {
    pub bgl_scene: wgpu::BindGroupLayout,
    pub bgl_volume_1x: wgpu::BindGroupLayout,
    pub bgl_volume_msaa: wgpu::BindGroupLayout,
    pub volume_sampler: wgpu::Sampler,
    pub pipelines_1x: Scene3DPipelineSet,
    pub pipelines_msaa: Scene3DPipelineSet,
}

impl Scene3DPipelineBundle {
    /// Compile all Scene3D shaders, bind group layouts, and 1x / 4x-MSAA pipelines.
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let bgl_scene = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("plotato-scene3d-bgl-scene"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: std::num::NonZeroU64::new(
                        std::mem::size_of::<Scene3DUniform>() as u64,
                    ),
                },
                count: None,
            }],
        });

        let bgl_volume_1x = create_volume_bgl(device, false);
        let bgl_volume_msaa = create_volume_bgl(device, true);

        let volume_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("plotato-scene3d-volume-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let mesh_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("plotato-scene3d-mesh-shader"),
            source: wgpu::ShaderSource::Wgsl(mesh_shader_source().into()),
        });
        let points_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("plotato-scene3d-points-shader"),
            source: wgpu::ShaderSource::Wgsl(points_shader_source().into()),
        });
        let vol_mod_1x = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("plotato-scene3d-volume-1x-shader"),
            source: wgpu::ShaderSource::Wgsl(volume_shader_source(false).into()),
        });
        let vol_mod_msaa = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("plotato-scene3d-volume-msaa-shader"),
            source: wgpu::ShaderSource::Wgsl(volume_shader_source(true).into()),
        });

        let pl_scene = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("plotato-scene3d-pl-scene"),
            bind_group_layouts: &[Some(&bgl_scene)],
            immediate_size: 0,
        });
        let pl_vol_1x = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("plotato-scene3d-pl-vol-1x"),
            bind_group_layouts: &[Some(&bgl_scene), Some(&bgl_volume_1x)],
            immediate_size: 0,
        });
        let pl_vol_msaa = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("plotato-scene3d-pl-vol-msaa"),
            bind_group_layouts: &[Some(&bgl_scene), Some(&bgl_volume_msaa)],
            immediate_size: 0,
        });

        let pipelines_1x = create_pipeline_set(
            device,
            &pl_scene,
            &pl_vol_1x,
            &mesh_mod,
            &points_mod,
            &vol_mod_1x,
            1,
        );
        let pipelines_msaa = create_pipeline_set(
            device,
            &pl_scene,
            &pl_vol_msaa,
            &mesh_mod,
            &points_mod,
            &vol_mod_msaa,
            MSAA_SAMPLE_COUNT,
        );

        Self {
            bgl_scene,
            bgl_volume_1x,
            bgl_volume_msaa,
            volume_sampler,
            pipelines_1x,
            pipelines_msaa,
        }
    }

    #[inline]
    pub(crate) fn pipelines(&self, msaa: bool) -> &Scene3DPipelineSet {
        if msaa {
            &self.pipelines_msaa
        } else {
            &self.pipelines_1x
        }
    }

    #[inline]
    pub(crate) fn volume_bgl(&self, msaa: bool) -> &wgpu::BindGroupLayout {
        if msaa {
            &self.bgl_volume_msaa
        } else {
            &self.bgl_volume_1x
        }
    }
}

fn create_volume_bgl(device: &wgpu::Device, msaa: bool) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(if msaa {
            "plotato-scene3d-bgl-vol-msaa"
        } else {
            "plotato-scene3d-bgl-vol-1x"
        }),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: std::num::NonZeroU64::new(
                        std::mem::size_of::<VolumeUniform>() as u64,
                    ),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: msaa,
                },
                count: None,
            },
        ],
    })
}

fn create_pipeline_set(
    device: &wgpu::Device,
    pl_scene: &wgpu::PipelineLayout,
    pl_vol: &wgpu::PipelineLayout,
    mesh_mod: &wgpu::ShaderModule,
    points_mod: &wgpu::ShaderModule,
    vol_mod: &wgpu::ShaderModule,
    sample_count: u32,
) -> Scene3DPipelineSet {
    let color_target = [Some(wgpu::ColorTargetState {
        format: COLOR_FORMAT,
        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
        write_mask: wgpu::ColorWrites::ALL,
    })];
    let multisample = wgpu::MultisampleState {
        count: sample_count,
        mask: !0,
        alpha_to_coverage_enabled: false,
    };
    let solid_bias = wgpu::DepthBiasState {
        constant: 2,
        slope_scale: 1.5,
        clamp: 0.0,
    };
    let trans_bias = wgpu::DepthBiasState {
        constant: 1,
        slope_scale: 1.0,
        clamp: 0.0,
    };

    let make_mesh = |label: &str, fs_entry: &str, depth_write: bool, bias: wgpu::DepthBiasState| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(pl_scene),
            vertex: wgpu::VertexState {
                module: mesh_mod,
                entry_point: Some("vs_mesh"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(MeshGeomVertex::LAYOUT), Some(MeshColorVertex::LAYOUT)],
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
                depth_write_enabled: Some(depth_write),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias,
            }),
            multisample,
            fragment: Some(wgpu::FragmentState {
                module: mesh_mod,
                entry_point: Some(fs_entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &color_target,
            }),
            multiview_mask: None,
            cache: None,
        })
    };

    let wire_line = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("plotato-scene3d-wire-line"),
        layout: Some(pl_scene),
        vertex: wgpu::VertexState {
            module: mesh_mod,
            entry_point: Some("vs_line"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(LineVertex::LAYOUT)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::LineList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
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
            module: mesh_mod,
            entry_point: Some("fs_wire"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &color_target,
        }),
        multiview_mask: None,
        cache: None,
    });

    let point_fs = if sample_count > 1 {
        "fs_point_msaa"
    } else {
        "fs_point_1x"
    };
    let make_points = |label: &str, depth_write: bool| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(pl_scene),
            vertex: wgpu::VertexState {
                module: points_mod,
                entry_point: Some("vs_point"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(PointInstance::LAYOUT)],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(depth_write),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample,
            fragment: Some(wgpu::FragmentState {
                module: points_mod,
                entry_point: Some(point_fs),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &color_target,
            }),
            multiview_mask: None,
            cache: None,
        })
    };

    let make_vol = |label: &str, fs_entry: &str| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(pl_vol),
            vertex: wgpu::VertexState {
                module: vol_mod,
                entry_point: Some("vs_volume"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Front),
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample,
            fragment: Some(wgpu::FragmentState {
                module: vol_mod,
                entry_point: Some(fs_entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &color_target,
            }),
            multiview_mask: None,
            cache: None,
        })
    };

    Scene3DPipelineSet {
        mesh_smooth_opaque: make_mesh(
            "plotato-scene3d-mesh-smooth-op",
            "fs_mesh_smooth",
            true,
            solid_bias,
        ),
        mesh_flat_opaque: make_mesh(
            "plotato-scene3d-mesh-flat-op",
            "fs_mesh_flat",
            true,
            solid_bias,
        ),
        mesh_unlit_opaque: make_mesh(
            "plotato-scene3d-mesh-unlit-op",
            "fs_mesh_unlit",
            true,
            solid_bias,
        ),
        mesh_smooth_translucent: make_mesh(
            "plotato-scene3d-mesh-smooth-tr",
            "fs_mesh_smooth",
            false,
            trans_bias,
        ),
        mesh_flat_translucent: make_mesh(
            "plotato-scene3d-mesh-flat-tr",
            "fs_mesh_flat",
            false,
            trans_bias,
        ),
        mesh_unlit_translucent: make_mesh(
            "plotato-scene3d-mesh-unlit-tr",
            "fs_mesh_unlit",
            false,
            trans_bias,
        ),
        wire_line,
        points_opaque: make_points("plotato-scene3d-points-op", true),
        points_translucent: make_points("plotato-scene3d-points-tr", false),
        volume_dvr: make_vol("plotato-scene3d-vol-dvr", "fs_volume_dvr"),
        volume_shaded: make_vol("plotato-scene3d-vol-shaded", "fs_volume_shaded"),
        volume_mip: make_vol("plotato-scene3d-vol-mip", "fs_volume_mip"),
    }
}
