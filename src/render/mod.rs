use crate::rl::{sensei_action, LeagueManager, PolicyNet};
use crate::runes::OffHandMode;
use crate::sim::MageInput;
use winit::keyboard::{KeyCode, PhysicalKey};
use crate::sim::{
    ArenaMode, Biome, Material, ParticleKind, SimState, TimeOfDay, GRID_H, GRID_W,
    MAGE_MAX_HP, MAGE_MAX_MANA, WORLD_H, WORLD_W,
};
use crate::ui::{draw_ui, SimSpeed, UiState};
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

const MAX_LIGHTS: usize = 48;
const MAX_INSTANCES: usize = 16_384;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LightGpu {
    pos_rad: [f32; 4],
    color_pad: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    cam_pos: [f32; 2],
    cam_size: [f32; 2],
    world_size: [f32; 2],
    time: f32,
    tod: f32,
    void_y: f32,
    light_count: u32,
    shake_x: f32,
    shake_y: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstanceGpu {
    pos: [f32; 2],
    size: [f32; 2],
    color_a: [f32; 4],
    color_b: [f32; 4],
    rot: f32,
    kind: u32,
    aux: f32,
    _pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BloomUniform {
    texel_size: [f32; 2],
    threshold: f32,
    offset: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompositeUniform {
    wells: [[f32; 4]; 8],
    well_count: u32,
    bloom_intensity: f32,
    time: f32,
    _pad: f32,
}

pub struct Camera2D {
    pub x: f32,
    pub y: f32,
    pub zoom: f32,
    pub dragging: bool,
    pub last_cursor: [f32; 2],
    pub shake: f32,
}

impl Default for Camera2D {
    fn default() -> Self {
        Self {
            x: WORLD_W * 0.5,
            y: WORLD_H * 0.55,
            zoom: 1.0,
            dragging: false,
            last_cursor: [0.0, 0.0],
            shake: 0.0,
        }
    }
}

impl Camera2D {
    pub fn view_size(&self, aspect: f32) -> [f32; 2] {
        let view_w = (WORLD_W / self.zoom).clamp(420.0, WORLD_W * 1.35);
        let view_h = view_w / aspect.max(0.2);
        [view_w, view_h]
    }

    pub fn update_auto(&mut self, sim: &SimState, dt: f32) {
        let mut min_x = WORLD_W;
        let mut max_x = 0.0_f32;
        let mut min_y = WORLD_H;
        let mut max_y = 0.0_f32;
        let mut alive_count = 0;
        for m in &sim.mages {
            if m.alive {
                min_x = min_x.min(m.x);
                max_x = max_x.max(m.x);
                min_y = min_y.min(m.y);
                max_y = max_y.max(m.y);
                alive_count += 1;
            }
        }
        if alive_count == 0 {
            return;
        }
        let target_x = ((min_x + max_x) * 0.5).clamp(400.0, WORLD_W - 400.0);
        let target_y = ((min_y + max_y) * 0.5).clamp(250.0, WORLD_H - 250.0);
        let span = (max_x - min_x + 760.0).max((max_y - min_y + 460.0) * 1.8);
        let target_zoom = (WORLD_W / span).clamp(0.95, 2.2);
        let alpha = (dt * 4.5).clamp(0.01, 1.0);
        self.x += (target_x - self.x) * alpha;
        self.y += (target_y - self.y) * alpha;
        self.zoom += (target_zoom - self.zoom) * alpha;
    }
}

struct PostTargets {
    scene_view: wgpu::TextureView,
    bloom_a_view: wgpu::TextureView,
    bloom_b_view: wgpu::TextureView,
    bloom_down_bg: wgpu::BindGroup,
    bloom_up_bg: wgpu::BindGroup,
    composite_bg: wgpu::BindGroup,
}

struct GpuState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    arena_pipeline: wgpu::RenderPipeline,
    effects_pipeline: wgpu::RenderPipeline,
    bloom_down_pipeline: wgpu::RenderPipeline,
    bloom_up_pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,
    camera_buf: wgpu::Buffer,
    lights_buf: wgpu::Buffer,
    instance_buf: wgpu::Buffer,
    bloom_down_buf: wgpu::Buffer,
    bloom_up_buf: wgpu::Buffer,
    composite_buf: wgpu::Buffer,
    terrain_tex: wgpu::Texture,
    arena_bind_group: wgpu::BindGroup,
    effects_bind_group: wgpu::BindGroup,
    bloom_bgl: wgpu::BindGroupLayout,
    composite_bgl: wgpu::BindGroupLayout,
    lin_sampler: wgpu::Sampler,
    targets: PostTargets,
    terrain_rgba: Vec<u8>,
    instances: Vec<InstanceGpu>,
    lights: Vec<LightGpu>,
    egui_ctx: egui::Context,
    egui_winit: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
}

impl GpuState {
    fn create_targets(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        bloom_bgl: &wgpu::BindGroupLayout,
        composite_bgl: &wgpu::BindGroupLayout,
        bloom_down_buf: &wgpu::Buffer,
        bloom_up_buf: &wgpu::Buffer,
        composite_buf: &wgpu::Buffer,
        lin_sampler: &wgpu::Sampler,
    ) -> PostTargets {
        let mk_tex = |label: &str, w: u32, h: u32| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w.max(1),
                    height: h.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            tex.create_view(&wgpu::TextureViewDescriptor::default())
        };

        let scene_view = mk_tex("hdr_scene", width, height);
        let bloom_a_view = mk_tex("bloom_a", (width / 2).max(1), (height / 2).max(1));
        let bloom_b_view = mk_tex("bloom_b", (width / 4).max(1), (height / 4).max(1));

        let bloom_down_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bloom_down_bg"),
            layout: bloom_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bloom_down_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&scene_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(lin_sampler),
                },
            ],
        });

        let bloom_up_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bloom_up_bg"),
            layout: bloom_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bloom_up_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&bloom_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(lin_sampler),
                },
            ],
        });

        let composite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("composite_bg"),
            layout: composite_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: composite_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&scene_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&bloom_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(lin_sampler),
                },
            ],
        });

        PostTargets {
            scene_view,
            bloom_a_view,
            bloom_b_view,
            bloom_down_bg,
            bloom_up_bg,
            composite_bg,
        }
    }

    fn new(window: Arc<Window>) -> Result<Self, String> {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL | wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| format!("create_surface failed: {e}"))?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| "No compatible wgpu adapter found".to_string())?;

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("runeforge-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default().using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("request_device failed: {e}"))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let hdr_format = wgpu::TextureFormat::Rgba16Float;

        let camera_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera_uniform"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let lights_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lights_storage"),
            size: (std::mem::size_of::<LightGpu>() * MAX_LIGHTS) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instances_vb"),
            size: (std::mem::size_of::<InstanceGpu>() * MAX_INSTANCES) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bloom_down_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bloom_down_u"),
            size: std::mem::size_of::<BloomUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bloom_up_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bloom_up_u"),
            size: std::mem::size_of::<BloomUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let composite_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("composite_u"),
            size: std::mem::size_of::<CompositeUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let terrain_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("terrain_tex"),
            size: wgpu::Extent3d {
                width: GRID_W as u32,
                height: GRID_H as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let terrain_view = terrain_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let terrain_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("terrain_sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let lin_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("lin_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        // 1. Arena pipeline
        let arena_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("arena_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("arena.wgsl").into()),
        });
        let arena_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("arena_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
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
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let arena_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("arena_bg"),
            layout: &arena_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&terrain_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&terrain_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: lights_buf.as_entire_binding(),
                },
            ],
        });
        let arena_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("arena_pl"),
            bind_group_layouts: &[&arena_bgl],
            push_constant_ranges: &[],
        });
        let arena_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("arena_pipeline"),
            layout: Some(&arena_pl),
            vertex: wgpu::VertexState {
                module: &arena_shader,
                entry_point: "vs_main",
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &arena_shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // 2. Effects instanced pipeline
        let effects_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("effects_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("effects.wgsl").into()),
        });
        let effects_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("effects_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let effects_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("effects_bg"),
            layout: &effects_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buf.as_entire_binding(),
            }],
        });
        let effects_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("effects_pl"),
            bind_group_layouts: &[&effects_bgl],
            push_constant_ranges: &[],
        });
        let inst_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<InstanceGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: 8,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: 16,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 32,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 48,
                    shader_location: 4,
                    format: wgpu::VertexFormat::Float32,
                },
                wgpu::VertexAttribute {
                    offset: 52,
                    shader_location: 5,
                    format: wgpu::VertexFormat::Uint32,
                },
                wgpu::VertexAttribute {
                    offset: 56,
                    shader_location: 6,
                    format: wgpu::VertexFormat::Float32,
                },
            ],
        };
        let effects_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("effects_pipeline"),
            layout: Some(&effects_pl),
            vertex: wgpu::VertexState {
                module: &effects_shader,
                entry_point: "vs_main",
                buffers: &[inst_layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &effects_shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // 3. Dual-Kawase Bloom pipelines
        let bloom_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bloom_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("bloom_kawase.wgsl").into()),
        });
        let bloom_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let bloom_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bloom_pl"),
            bind_group_layouts: &[&bloom_bgl],
            push_constant_ranges: &[],
        });
        let mk_bloom_pipe = |entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&bloom_pl),
                vertex: wgpu::VertexState {
                    module: &bloom_shader,
                    entry_point: "vs_main",
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &bloom_shader,
                    entry_point: entry,
                    targets: &[Some(wgpu::ColorTargetState {
                        format: hdr_format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };
        let bloom_down_pipeline = mk_bloom_pipe("fs_downsample");
        let bloom_up_pipeline = mk_bloom_pipe("fs_upsample");

        // 4. Composite + Gravitational Lensing + ACES pipeline
        let comp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("composite_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("composite.wgsl").into()),
        });
        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("composite_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let comp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("comp_pl"),
            bind_group_layouts: &[&composite_bgl],
            push_constant_ranges: &[],
        });
        let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("composite_pipeline"),
            layout: Some(&comp_pl),
            vertex: wgpu::VertexState {
                module: &comp_shader,
                entry_point: "vs_main",
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &comp_shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let targets = Self::create_targets(
            &device,
            config.width,
            config.height,
            &bloom_bgl,
            &composite_bgl,
            &bloom_down_buf,
            &bloom_up_buf,
            &composite_buf,
            &lin_sampler,
        );

        let egui_ctx = egui::Context::default();
        let egui_winit = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);

        Ok(Self {
            window,
            surface,
            device,
            queue,
            config,
            arena_pipeline,
            effects_pipeline,
            bloom_down_pipeline,
            bloom_up_pipeline,
            composite_pipeline,
            camera_buf,
            lights_buf,
            instance_buf,
            bloom_down_buf,
            bloom_up_buf,
            composite_buf,
            terrain_tex,
            arena_bind_group,
            effects_bind_group,
            bloom_bgl,
            composite_bgl,
            lin_sampler,
            targets,
            terrain_rgba: vec![0u8; GRID_W * GRID_H * 4],
            instances: Vec::with_capacity(MAX_INSTANCES),
            lights: Vec::with_capacity(MAX_LIGHTS),
            egui_ctx,
            egui_winit,
            egui_renderer,
        })
    }

    fn upload_terrain(&mut self, sim: &mut SimState) {
        if !sim.terrain.visual_dirty {
            return;
        }
        sim.terrain.visual_dirty = false;
        for (i, &mat) in sim.terrain.cells.iter().enumerate() {
            let off = i * 4;
            let rgba: [u8; 4] = match mat {
                Material::Empty => [0, 0, 0, 0],
                Material::Soil => [118, 86, 62, 255],
                Material::Stone => [102, 108, 122, 255],
                Material::Bedrock => [46, 50, 62, 255],
                Material::Ice => [145, 222, 250, 255],
                Material::Metal => [162, 174, 192, 255],
                Material::Wood => [142, 92, 46, 255],
                Material::CorrodedStone => [86, 138, 66, 255],
            };
            self.terrain_rgba[off..off + 4].copy_from_slice(&rgba);
        }
        self.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &self.terrain_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &self.terrain_rgba,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some((GRID_W * 4) as u32),
                rows_per_image: Some(GRID_H as u32),
            },
            wgpu::Extent3d {
                width: GRID_W as u32,
                height: GRID_H as u32,
                depth_or_array_layers: 1,
            },
        );
    }

    fn build_scene_instances_and_lights(&mut self, sim: &SimState) {
        self.instances.clear();
        self.lights.clear();

        let mut push_light = |x: f32, y: f32, rad: f32, intensity: f32, col: [f32; 3]| {
            if self.lights.len() < MAX_LIGHTS {
                self.lights.push(LightGpu {
                    pos_rad: [x, y, rad, intensity],
                    color_pad: [col[0], col[1], col[2], 1.0],
                });
            }
        };

        // 1. Zones
        for z in &sim.zones {
            self.instances.push(InstanceGpu {
                pos: [z.x, z.y],
                size: [z.radius * 2.0, z.radius * 2.0],
                color_a: [z.color[0], z.color[1], z.color[2], 0.55],
                color_b: [1.0; 4],
                rot: sim.time,
                kind: 4,
                aux: 0.08,
                _pad: 0.0,
            });
            push_light(z.x, z.y, z.radius * 2.2, 0.9, z.color);
        }

        // 2. Gravity Wells
        for g in &sim.gravity_wells {
            self.instances.push(InstanceGpu {
                pos: [g.x, g.y],
                size: [g.radius * 1.4, g.radius * 1.4],
                color_a: [0.58, 0.22, 1.0, 0.75],
                color_b: [0.1, 0.0, 0.25, 1.0],
                rot: sim.time * 2.5,
                kind: 4,
                aux: 0.14,
                _pad: 0.0,
            });
            push_light(g.x, g.y, g.radius * 1.6, 1.3, [0.55, 0.22, 1.0]);
        }

        // 3. Elemental Particles (Water, Acid, Lava, Fire, BlueFire, Steam, IceShard, Sparks)
        for pi in 0..sim.fields.particle_count() {
            if self.instances.len() + 64 >= MAX_INSTANCES {
                break;
            }
            let pkind = sim.fields.pkind[pi];
            let px = sim.fields.px[pi];
            let py = sim.fields.py[pi];
            let (sz, ca, cb, glow) = match pkind {
                ParticleKind::Water => (11.0, [0.18, 0.62, 1.0, 0.78], [0.75, 0.94, 1.0, 1.0], 0.3),
                ParticleKind::Acid => (10.0, [0.35, 0.96, 0.18, 0.85], [0.78, 1.0, 0.45, 1.0], 0.8),
                ParticleKind::Lava => (12.0, [1.0, 0.28, 0.04, 0.95], [1.0, 0.85, 0.28, 1.0], 1.5),
                ParticleKind::Fire => (15.0, [1.0, 0.42, 0.08, 0.85], [1.0, 0.92, 0.45, 1.0], 1.4),
                ParticleKind::BlueFire => (18.0, [0.10, 0.55, 1.0, 0.92], [0.65, 0.96, 1.0, 1.0], 2.4),
                ParticleKind::Steam => (22.0, [0.80, 0.86, 0.92, 0.30], [0.95, 0.98, 1.0, 0.4], 0.0),
                ParticleKind::IceShard => (10.0, [0.52, 0.92, 1.0, 0.92], [0.95, 1.0, 1.0, 1.0], 0.6),
                ParticleKind::Ember => (7.0, [1.0, 0.52, 0.15, 0.85], [1.0, 0.90, 0.50, 1.0], 1.0),
                ParticleKind::Spark => (8.0, [1.0, 0.96, 0.55, 0.95], [1.0, 1.0, 1.0, 1.0], 2.2),
            };
            self.instances.push(InstanceGpu {
                pos: [px, py],
                size: [sz, sz],
                color_a: ca,
                color_b: cb,
                rot: 0.0,
                kind: 0,
                aux: glow,
                _pad: 0.0,
            });
            if matches!(pkind, ParticleKind::BlueFire | ParticleKind::Lava) {
                push_light(px, py, 130.0, 0.7, [ca[0], ca[1], ca[2]]);
            }
        }

        // 4. Boulders
        for b in &sim.boulders {
            let col = if b.is_magma {
                [1.0, 0.35, 0.08, 1.0]
            } else if b.is_ice {
                [0.58, 0.94, 1.0, 1.0]
            } else {
                [0.62, 0.56, 0.48, 1.0]
            };
            self.instances.push(InstanceGpu {
                pos: [b.x, b.y],
                size: [b.radius * 2.1, b.radius * 2.1],
                color_a: col,
                color_b: [1.0, 0.85, 0.5, 1.0],
                rot: b.angle,
                kind: 0,
                aux: if b.is_magma { 1.6 } else { 0.15 },
                _pad: 0.0,
            });
        }

        // 5. Projectiles
        for p in &sim.projectiles {
            self.instances.push(InstanceGpu {
                pos: [p.x, p.y],
                size: [p.radius * 2.8, p.radius * 2.8],
                color_a: [p.color[0], p.color[1], p.color[2], 0.96],
                color_b: [1.0, 1.0, 1.0, 1.0],
                rot: p.vy.atan2(p.vx),
                kind: 0,
                aux: 1.9,
                _pad: 0.0,
            });
            push_light(p.x, p.y, 180.0, 1.15, p.color);
        }

        // 6. Beams & Branched Lightning Arcs
        for b in &sim.beams {
            let dx = b.x1 - b.x0;
            let dy = b.y1 - b.y0;
            let len = (dx * dx + dy * dy).sqrt().max(1.0);
            let alpha = (b.life / b.max_life).clamp(0.0, 1.0);
            self.instances.push(InstanceGpu {
                pos: [(b.x0 + b.x1) * 0.5, (b.y0 + b.y1) * 0.5],
                size: [len, 18.0 * alpha + 6.0],
                color_a: [b.color[0], b.color[1], b.color[2], alpha],
                color_b: [1.0; 4],
                rot: dy.atan2(dx),
                kind: 3,
                aux: 1.8,
                _pad: 0.0,
            });
            push_light((b.x0 + b.x1) * 0.5, (b.y0 + b.y1) * 0.5, 260.0, 1.4 * alpha, b.color);
        }
        for arc in &sim.fields.lightning_arcs {
            let dx = arc.x1 - arc.x0;
            let dy = arc.y1 - arc.y0;
            let len = (dx * dx + dy * dy).sqrt().max(1.0);
            let alpha = (arc.life / 0.24).clamp(0.0, 1.0);
            self.instances.push(InstanceGpu {
                pos: [(arc.x0 + arc.x1) * 0.5, (arc.y0 + arc.y1) * 0.5],
                size: [len, 9.0],
                color_a: [0.85, 0.95, 1.0, alpha],
                color_b: [1.0; 4],
                rot: dy.atan2(dx),
                kind: 3,
                aux: 2.5,
                _pad: 0.0,
            });
            push_light(arc.x1, arc.y1, 200.0, 1.3 * alpha, [0.8, 0.92, 1.0]);
        }

        // 7. Mandalas (Single-Hand & Dual-Cast Weaving Counter-Rotating!)
        for man in &sim.mandalas {
            let alpha = (man.life / man.max_life).clamp(0.0, 1.0);
            self.instances.push(InstanceGpu {
                pos: [man.x, man.y],
                size: [man.radius * 2.2, man.radius * 2.2],
                color_a: [man.color_a[0], man.color_a[1], man.color_a[2], alpha],
                color_b: [man.color_b[0], man.color_b[1], man.color_b[2], alpha],
                rot: 0.0,
                kind: if man.dual_weave { 2 } else { 1 },
                aux: 1.0,
                _pad: 0.0,
            });
            push_light(man.x, man.y, 240.0, 1.5 * alpha, man.color_b);
        }

        // 8. Clash Flashes
        for fl in &sim.clash_flashes {
            let a = (fl.life / 0.35).clamp(0.0, 1.0);
            self.instances.push(InstanceGpu {
                pos: [fl.x, fl.y],
                size: [fl.radius * 2.5, fl.radius * 2.5],
                color_a: [fl.color[0], fl.color[1], fl.color[2], a],
                color_b: [1.0; 4],
                rot: 0.0,
                kind: 0,
                aux: 2.8,
                _pad: 0.0,
            });
            push_light(fl.x, fl.y, 320.0, 2.0 * a, fl.color);
        }

        // 9. Mages: Verlet Cape, Body, Dual Hands (Right Staff + Left Runic Orb), Status Auras, Inertial Cursor, HP/Mana Bars
        for m in &sim.mages {
            if !m.alive {
                continue;
            }
            // Verlet cape segments
            for k in 1..m.cape.len() {
                let p0 = m.cape[k - 1];
                let p1 = m.cape[k];
                let dx = p1[0] - p0[0];
                let dy = p1[1] - p0[1];
                let len = (dx * dx + dy * dy).sqrt().max(1.0);
                self.instances.push(InstanceGpu {
                    pos: [(p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5],
                    size: [len + 3.0, 11.0 - (k as f32) * 1.1],
                    color_a: [m.color[0] * 0.72, m.color[1] * 0.72, m.color[2] * 0.72, 0.92],
                    color_b: [m.color[0], m.color[1], m.color[2], 1.0],
                    rot: dy.atan2(dx),
                    kind: 3,
                    aux: 0.0,
                    _pad: 0.0,
                });
            }

            // Mage core silhouette
            self.instances.push(InstanceGpu {
                pos: [m.x, m.y],
                size: [36.0, 42.0],
                color_a: [m.color[0], m.color[1], m.color[2], 1.0],
                color_b: [1.0, 0.95, 0.9, 1.0],
                rot: 0.0,
                kind: 0,
                aux: 0.35,
                _pad: 0.0,
            });

            // Right Hand (Main Hand Staff) & Left Hand (Off Hand Runic Seal)
            let ca = m.aim_angle.cos();
            let sa = m.aim_angle.sin();
            let main_hx = m.x + ca * 20.0 - sa * 9.0;
            let main_hy = m.y + sa * 20.0 + ca * 9.0;
            let off_hx = m.x + ca * 17.0 + sa * 12.0;
            let off_hy = m.y + sa * 17.0 - ca * 12.0;

            self.instances.push(InstanceGpu {
                pos: [main_hx, main_hy],
                size: [14.0 + m.main_hand_glow * 12.0; 2],
                color_a: [1.0, 0.72, 0.30, 0.95],
                color_b: [1.0; 4],
                rot: 0.0,
                kind: 0,
                aux: 1.0 + m.main_hand_glow * 2.0,
                _pad: 0.0,
            });
            self.instances.push(InstanceGpu {
                pos: [off_hx, off_hy],
                size: [12.0 + m.off_hand_glow * 12.0; 2],
                color_a: [0.35, 0.85, 1.0, 0.95],
                color_b: [1.0; 4],
                rot: 0.0,
                kind: 0,
                aux: 1.0 + m.off_hand_glow * 2.0,
                _pad: 0.0,
            });

            // Shield dome / Reflect mirror ring
            if m.statuses.shield_hp > 0.0 {
                self.instances.push(InstanceGpu {
                    pos: [m.x, m.y],
                    size: [62.0, 62.0],
                    color_a: [0.32, 0.80, 1.0, 0.75],
                    color_b: [1.0; 4],
                    rot: 0.0,
                    kind: 4,
                    aux: 0.12,
                    _pad: 0.0,
                });
            }
            if m.statuses.reflect_timer > 0.0 {
                self.instances.push(InstanceGpu {
                    pos: [m.x, m.y],
                    size: [72.0, 72.0],
                    color_a: [0.96, 0.98, 1.0, 0.92],
                    color_b: [1.0; 4],
                    rot: 0.0,
                    kind: 4,
                    aux: 0.16,
                    _pad: 0.0,
                });
            }

            // Inertial aim reticle
            self.instances.push(InstanceGpu {
                pos: [m.aim_x, m.aim_y],
                size: [18.0, 18.0],
                color_a: [m.color[0], m.color[1], m.color[2], 0.72],
                color_b: [1.0; 4],
                rot: 0.0,
                kind: 4,
                aux: 0.22,
                _pad: 0.0,
            });

            // World-space HP & Mana bars above mage
            let hp_frac = (m.hp / MAGE_MAX_HP).clamp(0.0, 1.0);
            let mana_frac = (m.mana / MAGE_MAX_MANA).clamp(0.0, 1.0);
            let bar_w = 46.0;
            self.instances.push(InstanceGpu {
                pos: [m.x, m.y - 34.0],
                size: [bar_w + 2.0, 7.0],
                color_a: [0.08, 0.08, 0.12, 0.85],
                color_b: [0.0; 4],
                rot: 0.0,
                kind: 5,
                aux: 0.0,
                _pad: 0.0,
            });
            self.instances.push(InstanceGpu {
                pos: [m.x - bar_w * 0.5 * (1.0 - hp_frac), m.y - 34.0],
                size: [bar_w * hp_frac, 5.0],
                color_a: [0.22, 0.92, 0.36, 0.95],
                color_b: [0.0; 4],
                rot: 0.0,
                kind: 5,
                aux: 0.0,
                _pad: 0.0,
            });
            self.instances.push(InstanceGpu {
                pos: [m.x - bar_w * 0.5 * (1.0 - mana_frac), m.y - 27.0],
                size: [bar_w * mana_frac, 3.5],
                color_a: [0.25, 0.65, 1.0, 0.95],
                color_b: [0.0; 4],
                rot: 0.0,
                kind: 5,
                aux: 0.0,
                _pad: 0.0,
            });
        }
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.device, &self.config);
            self.targets = Self::create_targets(
                &self.device,
                width,
                height,
                &self.bloom_bgl,
                &self.composite_bgl,
                &self.bloom_down_buf,
                &self.bloom_up_buf,
                &self.composite_buf,
                &self.lin_sampler,
            );
        }
    }
}

#[derive(Default)]
struct PlayerInputState {
    left: bool,
    right: bool,
    jump: bool,
    lmb: bool,
    rmb: bool,
    q_key: bool,
    e_key: bool,
    cursor_px: [f32; 2],
}

struct RuneForgeApp {
    seed: u64,
    sim: SimState,
    league: LeagueManager,
    cam: Camera2D,
    ui_state: UiState,
    p1: PlayerInputState,
    gpu: Option<GpuState>,
    last_frame: Instant,
    fps_smooth: f32,
    accum: f32,
}

impl RuneForgeApp {
    fn new(seed: u64) -> Self {
        Self {
            seed,
            sim: SimState::new(seed, ArenaMode::Ffa4, Biome::GrandMageSpire),
            league: LeagueManager::new(8, seed),
            cam: Camera2D::default(),
            ui_state: UiState::default(),
            p1: PlayerInputState::default(),
            gpu: None,
            last_frame: Instant::now(),
            fps_smooth: 60.0,
            accum: 0.0,
        }
    }

    fn render_frame(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().clamp(0.0001, 0.1);
        self.last_frame = now;
        self.fps_smooth = self.fps_smooth * 0.9 + (1.0 / dt) * 0.1;

        if let Some(target_mode) = self.ui_state.apply_p1_grimoire.take() {
            self.ui_state.selected_mode = target_mode;
            self.sim = SimState::new(self.seed, target_mode, self.ui_state.selected_biome);
            if !self.sim.mages.is_empty() {
                self.sim.mages[0].set_grimoire(self.ui_state.forge_grimoire.clone());
            }
        }
        if self.ui_state.run_training_gen || self.ui_state.speed == SimSpeed::TurboTrain {
            self.ui_state.run_training_gen = false;
            let t0 = Instant::now();
            self.league.run_parallel_training_round(4, 60);
            let el = t0.elapsed().as_secs_f64().max(1e-4);
            self.ui_state.turbo_steps_per_sec = (4.0 * 60.0) / el;
        }
        if self.ui_state.save_ckpt_req {
            self.ui_state.save_ckpt_req = false;
            match self.league.agents[0].policy.save_checkpoint("runeforge_champion.ckpt.json") {
                Ok(_) => self.ui_state.status_msg = "Saved runeforge_champion.ckpt.json".to_string(),
                Err(e) => self.ui_state.status_msg = format!("Save err: {e}"),
            }
        }
        if self.ui_state.load_ckpt_req {
            self.ui_state.load_ckpt_req = false;
            match PolicyNet::load_checkpoint("runeforge_champion.ckpt.json") {
                Ok(net) => {
                    self.league.agents[0].policy = net;
                    self.ui_state.status_msg = "Loaded runeforge_champion.ckpt.json".to_string();
                }
                Err(e) => self.ui_state.status_msg = format!("Load err: {e}"),
            }
        }
        if self.ui_state.reset_requested || self.sim.round_over {
            self.ui_state.reset_requested = false;
            self.seed = self.seed.wrapping_add(1);
            self.sim = SimState::new(
                self.seed,
                self.ui_state.selected_mode,
                self.ui_state.selected_biome,
            );
            if self.ui_state.selected_mode == ArenaMode::PlayP1 && !self.sim.mages.is_empty() {
                self.sim.mages[0].set_grimoire(self.ui_state.forge_grimoire.clone());
            }
        }

        let speed_mul = match self.ui_state.speed {
            SimSpeed::Pause => 0.0,
            SimSpeed::Quarter => 0.25,
            SimSpeed::Half => 0.5,
            SimSpeed::Normal => 1.0,
            SimSpeed::Double => 2.0,
            SimSpeed::FiveX => 5.0,
            SimSpeed::TurboTrain => 16.0,
        };
        self.accum += dt * speed_mul;
        let max_steps = if self.ui_state.speed == SimSpeed::TurboTrain {
            32
        } else {
            8
        };
        let mut steps = 0;
        let prev_clashes = self.sim.beam_clashes + self.sim.spell_clashes;
        let (win_w, win_h) = self
            .gpu
            .as_ref()
            .map(|g| (g.config.width.max(1) as f32, g.config.height.max(1) as f32))
            .unwrap_or((1440.0, 860.0));
        let cam_sz_now = self.cam.view_size(win_w / win_h);
        let p1_world_x = self.cam.x + ((self.p1.cursor_px[0] / win_w) - 0.5) * cam_sz_now[0];
        let p1_world_y = self.cam.y + ((self.p1.cursor_px[1] / win_h) - 0.5) * cam_sz_now[1];

        while self.accum >= crate::sim::FIXED_DT && steps < max_steps {
            let mut inputs = Vec::with_capacity(self.sim.mages.len());
            for i in 0..self.sim.mages.len() {
                if i == 0 && (self.ui_state.selected_mode == ArenaMode::PlayP1 || self.ui_state.selected_mode == ArenaMode::Sandbox) {
                    let move_dir = (self.p1.right as i8) - (self.p1.left as i8);
                    let main_hand_cast = if self.p1.lmb { 1 } else if self.p1.q_key { 2 } else { 0 };
                    let off_hand_cast = if self.p1.rmb { 1 } else if self.p1.e_key { 2 } else { 0 };
                    inputs.push(MageInput {
                        move_dir,
                        jump: self.p1.jump,
                        aim_target_x: p1_world_x.clamp(0.0, WORLD_W),
                        aim_target_y: p1_world_y.clamp(0.0, WORLD_H),
                        main_hand_cast,
                        off_hand_cast,
                        off_hand_mode: self.ui_state.p1_off_mode,
                    });
                } else {
                    let act = sensei_action(&self.sim, i);
                    inputs.push(act.to_mage_input(self.sim.mages[i].x, self.sim.mages[i].y));
                }
            }
            self.sim.step_with_inputs(&inputs);
            self.accum -= crate::sim::FIXED_DT;
            steps += 1;
        }
        if self.sim.beam_clashes + self.sim.spell_clashes > prev_clashes
            && self.ui_state.speed == SimSpeed::Normal
        {
            self.cam.shake = (self.cam.shake + 9.0).min(18.0);
        }
        self.cam.shake = (self.cam.shake - dt * 32.0).max(0.0);

        if self.ui_state.auto_camera {
            self.cam.update_auto(&self.sim, dt);
        }

        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };

        gpu.upload_terrain(&mut self.sim);
        gpu.build_scene_instances_and_lights(&self.sim);

        let aspect = gpu.config.width as f32 / gpu.config.height.max(1) as f32;
        let cam_size = self.cam.view_size(aspect);
        let tod = match self.sim.time_of_day {
            TimeOfDay::Day => 0.0,
            TimeOfDay::Dusk => 1.0,
            TimeOfDay::Night => 2.0,
        };
        let shake_x = (self.sim.time * 47.0).sin() * self.cam.shake;
        let shake_y = (self.sim.time * 53.0).cos() * self.cam.shake;

        let cam_u = CameraUniform {
            cam_pos: [self.cam.x, self.cam.y],
            cam_size,
            world_size: [WORLD_W, WORLD_H],
            time: self.sim.time,
            tod,
            void_y: self.sim.void_level_y,
            light_count: gpu.lights.len() as u32,
            shake_x,
            shake_y,
        };
        gpu.queue
            .write_buffer(&gpu.camera_buf, 0, bytemuck::bytes_of(&cam_u));
        if !gpu.lights.is_empty() {
            gpu.queue
                .write_buffer(&gpu.lights_buf, 0, bytemuck::cast_slice(&gpu.lights));
        }
        if !gpu.instances.is_empty() {
            gpu.queue
                .write_buffer(&gpu.instance_buf, 0, bytemuck::cast_slice(&gpu.instances));
        }

        let bloom_down_u = BloomUniform {
            texel_size: [1.0 / gpu.config.width.max(1) as f32, 1.0 / gpu.config.height.max(1) as f32],
            threshold: 0.78,
            offset: 2.0,
        };
        let bloom_up_u = BloomUniform {
            texel_size: [
                2.0 / gpu.config.width.max(1) as f32,
                2.0 / gpu.config.height.max(1) as f32,
            ],
            threshold: 0.0,
            offset: 1.5,
        };
        gpu.queue
            .write_buffer(&gpu.bloom_down_buf, 0, bytemuck::bytes_of(&bloom_down_u));
        gpu.queue
            .write_buffer(&gpu.bloom_up_buf, 0, bytemuck::bytes_of(&bloom_up_u));

        // Project GravityWells into screen UV for lensing distortion
        let mut comp_u = CompositeUniform {
            wells: [[0.0; 4]; 8],
            well_count: 0,
            bloom_intensity: 0.75,
            time: self.sim.time,
            _pad: 0.0,
        };
        for g in self.sim.gravity_wells.iter().take(8) {
            let ux = (g.x - self.cam.x) / cam_size[0] + 0.5;
            let uy = (g.y - self.cam.y) / cam_size[1] + 0.5;
            let ur = (g.radius / cam_size[0]).clamp(0.02, 0.35);
            comp_u.wells[comp_u.well_count as usize] = [ux, uy, ur, 1.0];
            comp_u.well_count += 1;
        }
        gpu.queue
            .write_buffer(&gpu.composite_buf, 0, bytemuck::bytes_of(&comp_u));

        let output = match gpu.surface.get_current_texture() {
            Ok(tex) => tex,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                gpu.surface.configure(&gpu.device, &gpu.config);
                return;
            }
            Err(_) => return,
        };
        let swap_view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let raw_input = gpu.egui_winit.take_egui_input(&gpu.window);
        let full_output = gpu.egui_ctx.run(raw_input, |ctx| {
            draw_ui(ctx, &mut self.sim, &mut self.league, &mut self.ui_state, self.fps_smooth);
        });
        gpu.egui_winit
            .handle_platform_output(&gpu.window, full_output.platform_output);
        let tris = gpu
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        for (id, delta) in &full_output.textures_delta.set {
            gpu.egui_renderer
                .update_texture(&gpu.device, &gpu.queue, *id, delta);
        }
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [gpu.config.width, gpu.config.height],
            pixels_per_point: full_output.pixels_per_point,
        };

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame_encoder"),
            });
        gpu.egui_renderer.update_buffers(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &tris,
            &screen_desc,
        );

        // Pass 1 & 2: HDR Scene (Arena + Shadowed Lighting + Instanced Effects)
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hdr_scene_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &gpu.targets.scene_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            rpass.set_pipeline(&gpu.arena_pipeline);
            rpass.set_bind_group(0, &gpu.arena_bind_group, &[]);
            rpass.draw(0..3, 0..1);

            if !gpu.instances.is_empty() {
                rpass.set_pipeline(&gpu.effects_pipeline);
                rpass.set_bind_group(0, &gpu.effects_bind_group, &[]);
                rpass.set_vertex_buffer(0, gpu.instance_buf.slice(..));
                rpass.draw(0..6, 0..gpu.instances.len() as u32);
            }
        }

        // Pass 3a: Dual-Kawase Bloom Downsample (scene -> bloom_b)
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bloom_down_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &gpu.targets.bloom_b_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            rpass.set_pipeline(&gpu.bloom_down_pipeline);
            rpass.set_bind_group(0, &gpu.targets.bloom_down_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        // Pass 3b: Dual-Kawase Bloom Upsample (bloom_b -> bloom_a)
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bloom_up_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &gpu.targets.bloom_a_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            rpass.set_pipeline(&gpu.bloom_up_pipeline);
            rpass.set_bind_group(0, &gpu.targets.bloom_up_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        // Pass 4: Composite (GravityWell Distortion + Bloom + ACES Tone Mapping -> Swapchain)
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("composite_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &swap_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            rpass.set_pipeline(&gpu.composite_pipeline);
            rpass.set_bind_group(0, &gpu.targets.composite_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        // Pass 5: egui HUD overlay
        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &swap_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            let mut rpass_static = rpass.forget_lifetime();
            gpu.egui_renderer
                .render(&mut rpass_static, &tris, &screen_desc);
        }

        gpu.queue.submit(std::iter::once(encoder.finish()));
        output.present();

        for id in &full_output.textures_delta.free {
            gpu.egui_renderer.free_texture(id);
        }
    }
}

impl ApplicationHandler for RuneForgeApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_none() {
            let attrs = Window::default_attributes()
                .with_title("RuneForge — 2D Deep RL Mage Arena")
                .with_inner_size(LogicalSize::new(1440.0, 860.0));
            let window = Arc::new(
                event_loop
                    .create_window(attrs)
                    .expect("failed to create window"),
            );
            let gpu = GpuState::new(window.clone()).expect("failed to initialize wgpu");
            self.gpu = Some(gpu);
            window.request_redraw();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let mut consumed = false;
        if let Some(gpu) = self.gpu.as_mut() {
            let resp = gpu.egui_winit.on_window_event(&gpu.window, &event);
            consumed = resp.consumed;
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.resize(new_size.width, new_size.height);
                }
            }
            WindowEvent::MouseWheel { delta, .. } if !consumed => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) * 0.02,
                };
                self.ui_state.auto_camera = false;
                self.cam.zoom = (self.cam.zoom * (1.0 + scroll * 0.12)).clamp(0.75, 4.0);
            }
            WindowEvent::KeyboardInput { event: kev, .. } if !consumed => {
                let pressed = kev.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = kev.physical_key {
                    match code {
                        KeyCode::KeyA => self.p1.left = pressed,
                        KeyCode::KeyD => self.p1.right = pressed,
                        KeyCode::KeyW | KeyCode::Space => self.p1.jump = pressed,
                        KeyCode::KeyQ => self.p1.q_key = pressed,
                        KeyCode::KeyE => self.p1.e_key = pressed,
                        KeyCode::ShiftLeft | KeyCode::ShiftRight if pressed && !kev.repeat => {
                            self.ui_state.p1_off_mode = match self.ui_state.p1_off_mode {
                                OffHandMode::Converge => OffHandMode::Guard,
                                OffHandMode::Guard => OffHandMode::Converge,
                            };
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } if !consumed => {
                let pressed = state == ElementState::Pressed;
                match button {
                    MouseButton::Middle => {
                        self.cam.dragging = pressed;
                        if self.cam.dragging {
                            self.ui_state.auto_camera = false;
                        }
                    }
                    MouseButton::Left => self.p1.lmb = pressed,
                    MouseButton::Right => self.p1.rmb = pressed,
                    _ => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let cur = [position.x as f32, position.y as f32];
                self.p1.cursor_px = cur;
                if self.cam.dragging {
                    let dx = cur[0] - self.cam.last_cursor[0];
                    let dy = cur[1] - self.cam.last_cursor[1];
                    let scale = 2.0 / self.cam.zoom;
                    self.cam.x = (self.cam.x - dx * scale).clamp(0.0, WORLD_W);
                    self.cam.y = (self.cam.y - dy * scale).clamp(0.0, WORLD_H);
                }
                self.cam.last_cursor = cur;
            }
            WindowEvent::RedrawRequested => {
                self.render_frame();
                if let Some(gpu) = self.gpu.as_ref() {
                    gpu.window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

pub fn run_app(seed: u64) -> Result<(), String> {
    let event_loop = EventLoop::new().map_err(|e| format!("EventLoop error: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = RuneForgeApp::new(seed);
    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("run_app error: {e}"))
}

#[cfg(test)]
mod tests {
    #[test]
    fn wgsl_shaders_and_bind_group_layouts_validate_on_gpu() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })) else {
            return; // skip cleanly on headless CI without GPU
        };
        let (device, _queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("test-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default().using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("request_device failed");

        // Compile all 4 WGSL shaders via naga/wgpu validation
        for (label, src) in [
            ("arena.wgsl", include_str!("arena.wgsl")),
            ("effects.wgsl", include_str!("effects.wgsl")),
            ("bloom_kawase.wgsl", include_str!("bloom_kawase.wgsl")),
            ("composite.wgsl", include_str!("composite.wgsl")),
        ] {
            let _module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
        }

        // Validate arena_bgl with uniform lights binding
        let _bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("arena_bgl_test"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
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
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
    }
}
