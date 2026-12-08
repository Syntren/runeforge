use crate::rl::{
    build_spatial_observation_into, compute_live_action_mask, find_best_checkpoint_in_dir,
    load_playable_snapshot, resolve_model_path, scan_checkpoints_dir, sensei_action,
    CheckpointKind, FighterController, LeagueManager, LiveTournament, SpatialObservation,
    GRU_DIM_V2, LEAGUE_SIZE,
};
use crate::runes::OffHandMode;
use crate::sim::{
    ArenaMode, MageInput, Material, ParticleKind, SimState, TimeOfDay, GRID_H, GRID_W, MAGE_MAX_HP,
    MAGE_MAX_MANA, WORLD_H, WORLD_W,
};
use crate::ui::{draw_ui, SimSpeed, UiState, UiTab};
use bytemuck::{Pod, Zeroable};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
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
            y: WORLD_H * 0.5,
            zoom: 1.05,
            dragging: false,
            last_cursor: [0.0, 0.0],
            shake: 0.0,
        }
    }
}

impl Camera2D {
    pub fn view_size(&self, aspect: f32) -> [f32; 2] {
        let aspect = aspect.max(0.25);
        let max_view_h = WORLD_H;
        let max_view_w = (max_view_h * aspect).min(WORLD_W);
        let view_w = (max_view_w / self.zoom.clamp(1.0, 3.0)).clamp(520.0, WORLD_W);
        let view_h = (view_w / aspect).min(WORLD_H);
        [view_w, view_h]
    }

    pub fn clamp_to_world(&mut self, aspect: f32) {
        let [vw, vh] = self.view_size(aspect);
        let hw = (vw * 0.5).min(WORLD_W * 0.5);
        let hh = (vh * 0.5).min(WORLD_H * 0.5);
        self.x = self.x.clamp(hw, (WORLD_W - hw).max(hw));
        self.y = self.y.clamp(hh, (WORLD_H - hh).max(hh));
    }

    pub fn update_auto(&mut self, sim: &SimState, aspect: f32, dt: f32) {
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
        let target_x = (min_x + max_x) * 0.5;
        let target_y = (min_y + max_y) * 0.5;
        let span = (max_x - min_x + 760.0).max((max_y - min_y + 460.0) * aspect);
        let target_zoom = (WORLD_W / span).clamp(1.0, 2.2);
        let alpha = (dt * 4.5).clamp(0.01, 1.0);
        self.x += (target_x - self.x) * alpha;
        self.y += (target_y - self.y) * alpha;
        self.zoom += (target_zoom - self.zoom) * alpha;
        self.clamp_to_world(aspect);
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
    egui_winit: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    egui_ctx: egui::Context,
    targets: PostTargets,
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
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    terrain_rgba: Vec<u8>,
    instances: Vec<InstanceGpu>,
    lights: Vec<LightGpu>,
    window: Arc<Window>,
}

impl GpuState {
    #[allow(clippy::too_many_arguments)]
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
            label: Some("lights_uniform"),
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
            egui_winit,
            egui_renderer,
            egui_ctx,
            targets,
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
            surface,
            device,
            queue,
            config,
            terrain_rgba: vec![0u8; GRID_W * GRID_H * 4],
            instances: Vec::with_capacity(MAX_INSTANCES),
            lights: Vec::with_capacity(MAX_LIGHTS),
            window,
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

        for z in &sim.zones {
            self.instances.push(InstanceGpu {
                pos: [z.x, z.y],
                size: [z.radius * 2.0, z.radius * 2.0],
                color_a: [z.color[0], z.color[1], z.color[2], 0.42],
                color_b: [1.0; 4],
                rot: sim.time,
                kind: 4,
                aux: 0.06,
                _pad: 0.0,
            });
            push_light(z.x, z.y, z.radius * 2.0, 0.75, z.color);
        }

        for g in &sim.gravity_wells {
            self.instances.push(InstanceGpu {
                pos: [g.x, g.y],
                size: [g.radius * 1.15, g.radius * 1.15],
                color_a: [0.62, 0.28, 1.0, 0.30],
                color_b: [0.1, 0.0, 0.25, 0.4],
                rot: sim.time * 2.5,
                kind: 4,
                aux: 0.06,
                _pad: 0.0,
            });
            push_light(g.x, g.y, g.radius * 1.5, 0.9, [0.55, 0.22, 1.0]);
        }

        for pi in 0..sim.fields.particle_count() {
            if self.instances.len() + 96 >= MAX_INSTANCES {
                break;
            }
            let pkind = sim.fields.pkind[pi];
            let px = sim.fields.px[pi];
            let py = sim.fields.py[pi];
            let (sz, ca, cb, glow) = match pkind {
                ParticleKind::Water => (26.0, [0.14, 0.60, 1.0, 0.82], [0.76, 0.96, 1.0, 0.96], 0.30),
                ParticleKind::Acid => (24.0, [0.34, 0.96, 0.16, 0.86], [0.82, 1.0, 0.45, 0.98], 0.85),
                ParticleKind::Lava => (26.0, [1.0, 0.26, 0.04, 0.94], [1.0, 0.88, 0.30, 1.0], 1.5),
                ParticleKind::Fire => (22.0, [1.0, 0.42, 0.08, 0.86], [1.0, 0.92, 0.45, 1.0], 1.35),
                ParticleKind::BlueFire => (26.0, [0.10, 0.58, 1.0, 0.94], [0.70, 0.98, 1.0, 1.0], 2.3),
                ParticleKind::Steam => (30.0, [0.82, 0.88, 0.94, 0.28], [0.95, 0.98, 1.0, 0.36], 0.0),
                ParticleKind::IceShard => (14.0, [0.52, 0.92, 1.0, 0.94], [0.95, 1.0, 1.0, 1.0], 0.65),
                ParticleKind::Ember => (9.0, [1.0, 0.52, 0.15, 0.85], [1.0, 0.90, 0.50, 1.0], 1.0),
                ParticleKind::Spark => (10.0, [1.0, 0.96, 0.55, 0.95], [1.0, 1.0, 1.0, 1.0], 2.0),
                ParticleKind::Debris => (12.0, [0.58, 0.54, 0.48, 0.95], [0.82, 0.78, 0.72, 1.0], 0.10),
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
                push_light(px, py, 140.0, 0.55, [ca[0], ca[1], ca[2]]);
            }
        }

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
                size: [b.radius * 2.2, b.radius * 2.2],
                color_a: col,
                color_b: [1.0, 0.85, 0.5, 1.0],
                rot: b.angle,
                kind: 0,
                aux: if b.is_magma { 1.5 } else { 0.15 },
                _pad: 0.0,
            });
        }

        for p in &sim.projectiles {
            self.instances.push(InstanceGpu {
                pos: [p.x, p.y],
                size: [p.radius * 3.0, p.radius * 3.0],
                color_a: [p.color[0], p.color[1], p.color[2], 0.96],
                color_b: [1.0, 1.0, 1.0, 1.0],
                rot: p.vy.atan2(p.vx),
                kind: 0,
                aux: 1.8,
                _pad: 0.0,
            });
            push_light(p.x, p.y, 190.0, 1.0, p.color);
        }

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
            push_light((b.x0 + b.x1) * 0.5, (b.y0 + b.y1) * 0.5, 260.0, 1.2 * alpha, b.color);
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
                aux: 2.4,
                _pad: 0.0,
            });
            push_light(arc.x1, arc.y1, 200.0, 1.1 * alpha, [0.8, 0.92, 1.0]);
        }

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
            push_light(man.x, man.y, 240.0, 1.3 * alpha, man.color_b);
        }

        for fl in &sim.clash_flashes {
            let a = (fl.life / 0.35).clamp(0.0, 1.0);
            self.instances.push(InstanceGpu {
                pos: [fl.x, fl.y],
                size: [fl.radius * 2.5, fl.radius * 2.5],
                color_a: [fl.color[0], fl.color[1], fl.color[2], a],
                color_b: [1.0; 4],
                rot: 0.0,
                kind: 0,
                aux: 2.6,
                _pad: 0.0,
            });
            push_light(fl.x, fl.y, 300.0, 1.6 * a, fl.color);
        }

        for m in &sim.mages {
            if !m.alive {
                continue;
            }
            for k in 1..m.cape.len() {
                let p0 = m.cape[k - 1];
                let p1 = m.cape[k];
                let dx = p1[0] - p0[0];
                let dy = p1[1] - p0[1];
                let len = (dx * dx + dy * dy).sqrt().max(1.0);
                self.instances.push(InstanceGpu {
                    pos: [(p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5],
                    size: [len + 5.0, 17.0 - (k as f32) * 1.4],
                    color_a: [m.color[0] * 0.72, m.color[1] * 0.72, m.color[2] * 0.72, 0.96],
                    color_b: [m.color[0], m.color[1], m.color[2], 1.0],
                    rot: dy.atan2(dx),
                    kind: 3,
                    aux: 0.0,
                    _pad: 0.0,
                });
            }

            let facing = if m.aim_angle.cos() >= 0.0 { 1.0 } else { -1.0 };
            self.instances.push(InstanceGpu {
                pos: [m.x, m.y - 4.0],
                size: [48.0, 58.0],
                color_a: [m.color[0], m.color[1], m.color[2], 1.0],
                color_b: [1.0, 0.96, 0.65, 1.0],
                rot: 0.0,
                kind: 6,
                aux: facing,
                _pad: 0.0,
            });

            let ca = m.aim_angle.cos();
            let sa = m.aim_angle.sin();
            let staff_cx = m.x + ca * 24.0 - sa * 8.0;
            let staff_cy = m.y + sa * 24.0 + ca * 8.0;
            self.instances.push(InstanceGpu {
                pos: [staff_cx, staff_cy],
                size: [36.0, 5.0],
                color_a: [0.58, 0.40, 0.22, 1.0],
                color_b: [0.85, 0.72, 0.45, 1.0],
                rot: m.aim_angle,
                kind: 3,
                aux: 0.1,
                _pad: 0.0,
            });
            let staff_tip_x = m.x + ca * 40.0 - sa * 8.0;
            let staff_tip_y = m.y + sa * 40.0 + ca * 8.0;
            self.instances.push(InstanceGpu {
                pos: [staff_tip_x, staff_tip_y],
                size: [15.0 + m.main_hand_glow * 14.0; 2],
                color_a: [1.0, 0.74, 0.28, 0.98],
                color_b: [1.0; 4],
                rot: 0.0,
                kind: 0,
                aux: 1.2 + m.main_hand_glow * 2.2,
                _pad: 0.0,
            });

            let off_hx = m.x + ca * 20.0 + sa * 15.0;
            let off_hy = m.y + sa * 20.0 - ca * 15.0;
            self.instances.push(InstanceGpu {
                pos: [off_hx, off_hy],
                size: [14.0 + m.off_hand_glow * 14.0; 2],
                color_a: [0.35, 0.88, 1.0, 0.98],
                color_b: [1.0; 4],
                rot: 0.0,
                kind: 0,
                aux: 1.2 + m.off_hand_glow * 2.2,
                _pad: 0.0,
            });

            // Stage 11: Real-time orbiting rune glyphs around Main Hand & Off Hand!
            for (buf, hx, hy) in [
                (&m.main_buf, staff_tip_x, staff_tip_y),
                (&m.off_buf, off_hx, off_hy),
            ] {
                let n_r = buf.runes.len();
                if n_r > 0 {
                    let orbit_r = 16.0 + (n_r as f32) * 3.0;
                    // Growing pre-cast runic mandala ring signaling impending CAST!
                    let col0 = buf.runes[n_r - 1].color();
                    self.instances.push(InstanceGpu {
                        pos: [hx, hy],
                        size: [orbit_r * 2.2, orbit_r * 2.2],
                        color_a: [col0[0], col0[1], col0[2], 0.55],
                        color_b: [1.0; 4],
                        rot: 0.0,
                        kind: 1,
                        aux: 1.0,
                        _pad: 0.0,
                    });
                    for (k, &rune) in buf.runes.iter().enumerate() {
                        let ang = sim.time * 4.2 + (k as f32) * std::f32::consts::TAU / (n_r as f32);
                        let rc = rune.color();
                        self.instances.push(InstanceGpu {
                            pos: [hx + ang.cos() * orbit_r, hy + ang.sin() * orbit_r],
                            size: [11.0, 11.0],
                            color_a: [rc[0], rc[1], rc[2], 0.96],
                            color_b: [1.0, 1.0, 1.0, 1.0],
                            rot: ang,
                            kind: 0,
                            aux: 2.0,
                            _pad: 0.0,
                        });
                    }
                }
            }

            if m.statuses.shield_hp > 0.0 {
                self.instances.push(InstanceGpu {
                    pos: [m.x, m.y],
                    size: [74.0, 74.0],
                    color_a: [0.95, 0.88, 0.45, 0.65],
                    color_b: [1.0; 4],
                    rot: 0.0,
                    kind: 4,
                    aux: 0.10,
                    _pad: 0.0,
                });
            }
            if m.statuses.reflect_timer > 0.0 {
                self.instances.push(InstanceGpu {
                    pos: [m.x, m.y],
                    size: [82.0, 82.0],
                    color_a: [0.96, 0.98, 1.0, 0.88],
                    color_b: [1.0; 4],
                    rot: 0.0,
                    kind: 4,
                    aux: 0.12,
                    _pad: 0.0,
                });
            }

            self.instances.push(InstanceGpu {
                pos: [m.aim_x, m.aim_y],
                size: [20.0, 20.0],
                color_a: [m.color[0], m.color[1], m.color[2], 0.80],
                color_b: [1.0; 4],
                rot: 0.0,
                kind: 4,
                aux: 0.20,
                _pad: 0.0,
            });

            let hp_frac = (m.hp / MAGE_MAX_HP).clamp(0.0, 1.0);
            let mana_frac = (m.mana / MAGE_MAX_MANA).clamp(0.0, 1.0);
            let hp_col = if hp_frac > 0.6 {
                [0.22, 0.92, 0.36, 0.96]
            } else if hp_frac > 0.3 {
                [0.95, 0.82, 0.22, 0.96]
            } else {
                [0.95, 0.25, 0.22, 0.96]
            };
            let bar_w = 54.0;
            self.instances.push(InstanceGpu {
                pos: [m.x, m.y - 44.0],
                size: [bar_w + 3.0, 13.0],
                color_a: [0.06, 0.07, 0.10, 0.88],
                color_b: [0.0; 4],
                rot: 0.0,
                kind: 5,
                aux: 0.0,
                _pad: 0.0,
            });
            self.instances.push(InstanceGpu {
                pos: [m.x - bar_w * 0.5 * (1.0 - hp_frac), m.y - 46.5],
                size: [bar_w * hp_frac, 5.5],
                color_a: hp_col,
                color_b: [0.0; 4],
                rot: 0.0,
                kind: 5,
                aux: 0.0,
                _pad: 0.0,
            });
            self.instances.push(InstanceGpu {
                pos: [m.x - bar_w * 0.5 * (1.0 - mana_frac), m.y - 40.5],
                size: [bar_w * mana_frac, 4.0],
                color_a: [0.22, 0.65, 1.0, 0.96],
                color_b: [0.0; 4],
                rot: 0.0,
                kind: 5,
                aux: 0.0,
                _pad: 0.0,
            });
            if m.statuses.shield_hp > 0.5 {
                let sh_f = (m.statuses.shield_hp / 130.0).clamp(0.0, 1.0);
                self.instances.push(InstanceGpu {
                    pos: [m.x - bar_w * 0.5 * (1.0 - sh_f), m.y - 51.0],
                    size: [bar_w * sh_f, 3.0],
                    color_a: [0.98, 0.90, 0.45, 0.96],
                    color_b: [0.0; 4],
                    rot: 0.0,
                    kind: 5,
                    aux: 0.0,
                    _pad: 0.0,
                });
            }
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
struct InputState {
    left: bool,
    right: bool,
    up: bool,
    down: bool,
    jump: bool,
    lmb: bool,
    rmb: bool,
    clear_req: bool,
    cursor_px: [f32; 2],
}

struct RuneForgeApp {
    seed: u64,
    sim: SimState,
    league: LeagueManager,
    gru_h: [[f32; GRU_DIM_V2]; 4],
    obs_scratch: SpatialObservation,
    nn_rng: Xoshiro256PlusPlus,
    cam: Camera2D,
    ui_state: UiState,
    input: InputState,
    gpu: Option<GpuState>,
    last_frame: Instant,
    fps_smooth: f32,
    accum: f32,
}

impl RuneForgeApp {
    fn refresh_single_champions(&mut self) {
        self.ui_state.checkpoint_metas = scan_checkpoints_dir("models");
        let mut singles = Vec::new();
        for meta in &self.ui_state.checkpoint_metas {
            if meta.kind == CheckpointKind::SingleModel {
                if let Some(ref p) = meta.file_path {
                    if let Ok(snap) = load_playable_snapshot(p) {
                        singles.push(snap);
                    }
                }
            }
        }
        self.ui_state.loaded_models = singles;
    }

    fn new(seed: u64) -> Self {
        let mut league = LeagueManager::new(LEAGUE_SIZE, seed);
        let mut ui_state = UiState::default();

        // Auto-scan models/ and auto-load best available checkpoint at GUI startup!
        if let Some(best) = find_best_checkpoint_in_dir("models") {
            if let Some(ref best_path) = best.file_path {
                if let Ok(meta) = league.load_and_resume_from_path(best_path, false) {
                    let order = league.sorted_agent_indices();
                    for slot in 0..4 {
                        ui_state.fighter_controllers[slot] =
                            FighterController::NeuralNet(order[slot % order.len()]);
                    }
                    ui_state.toast_msg = format!(
                        "Auto-loaded '{}' (Gen {}, Elo {:.0}) — Top-2 NN agents live on Arena!",
                        meta.name, meta.generation, meta.elo
                    );
                    ui_state.toast_timer = 6.0;
                }
            }
        } else {
            ui_state.toast_msg =
                "No saved models in models/ yet — watching Sensei v2 (Models & Train -> Start Fresh)".to_string();
            ui_state.toast_timer = 6.0;
        }

        let sim = SimState::new(seed, ui_state.selected_mode, ui_state.selected_biome);
        let mut app = Self {
            seed,
            sim,
            league,
            gru_h: [[0.0; GRU_DIM_V2]; 4],
            obs_scratch: SpatialObservation::default(),
            nn_rng: Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xA5A5_5A5A),
            cam: Camera2D::default(),
            ui_state,
            input: InputState::default(),
            gpu: None,
            last_frame: Instant::now(),
            fps_smooth: 60.0,
            accum: 0.0,
        };
        app.refresh_single_champions();
        app.sync_sim_fighters();
        app
    }

    fn sync_sim_fighters(&mut self) {
        self.gru_h = [[0.0; GRU_DIM_V2]; 4];
        self.sim.max_live_buffer_len = self.league.curriculum_max_runes();
        for i in 0..self.sim.mages.len() {
            let ctrl = self.ui_state.fighter_controllers[i % 4].clone();
            let badge = ctrl.badge(&self.league, &self.ui_state.loaded_models);
            self.sim.mages[i].controller_label = badge;
            match ctrl {
                FighterController::NeuralNet(aid) => {
                    if let Some(a) = self.league.agents.get(aid) {
                        self.sim.mages[i].name = a.name.clone();
                        self.sim.mages[i].color = a.color;
                        self.sim.mages[i].set_grimoire(a.grimoire.clone());
                    }
                }
                FighterController::LoadedModel(mid) => {
                    if let Some(md) = self.ui_state.loaded_models.get(mid) {
                        self.sim.mages[i].name = md.name.clone();
                        self.sim.mages[i].set_grimoire(md.grimoire.clone());
                    }
                }
                FighterController::HumanP1 => {
                    self.sim.mages[i].name = "Player 1".to_string();
                }
                FighterController::SenseiScript => {}
            }
        }
    }

    fn spawn_current_tournament_match(&mut self) {
        let Some(tourney) = &self.ui_state.tournament else {
            return;
        };
        let Some(tm) = tourney.matches.get(tourney.current_match) else {
            return;
        };
        self.seed = self.seed.wrapping_add(1);
        self.ui_state.selected_mode = ArenaMode::Tournament;
        self.ui_state.fighter_controllers[0] = FighterController::NeuralNet(tm.a_id);
        self.ui_state.fighter_controllers[1] = FighterController::NeuralNet(tm.b_id);
        self.ui_state.tourney_score_a = 0;
        self.ui_state.tourney_score_b = 0;
        self.ui_state.tourney_round = 1;
        self.sim = SimState::new(self.seed, ArenaMode::Tournament, self.ui_state.selected_biome);
        self.sync_sim_fighters();
        self.ui_state.auto_camera = true;
    }

    fn show_toast(&mut self, msg: String) {
        self.ui_state.status_msg = msg.clone();
        self.ui_state.toast_msg = msg;
        self.ui_state.toast_timer = 7.0;
    }

    fn handle_ui_requests(&mut self, dt: f32) {
        if self.ui_state.toast_timer > 0.0 {
            self.ui_state.toast_timer = (self.ui_state.toast_timer - dt).max(0.0);
        }
        if self.ui_state.refresh_models_req {
            self.ui_state.refresh_models_req = false;
            self.refresh_single_champions();
        }
        if self.ui_state.diversify_clones_req {
            self.ui_state.diversify_clones_req = false;
            self.league.diversify_clones();
            self.sync_sim_fighters();
            self.show_toast(
                "Diversified slots 1-3 (orthogonal perturbation + distinct lr/entropy) — ready to train!".to_string(),
            );
        }
        if self.ui_state.continue_train_req {
            self.ui_state.continue_train_req = false;
            if self.league.generation == 0 && !self.league.sensei_pretrained {
                if let Some(best) = find_best_checkpoint_in_dir("models") {
                    if let Some(ref p) = best.file_path {
                        let _ = self.league.load_and_resume_from_path(p, false);
                    }
                }
            }
            let order = self.league.sorted_agent_indices();
            for slot in 0..4 {
                self.ui_state.fighter_controllers[slot] =
                    FighterController::NeuralNet(order[slot % order.len()]);
            }
            self.ui_state.auto_save_enabled = true;
            self.ui_state.speed = SimSpeed::TurboTrain;
            self.sync_sim_fighters();
            self.show_toast(format!(
                "Continuing training '{}' (Gen {}) with TURBO TRAIN + auto-save!",
                self.league.active_checkpoint_name, self.league.generation
            ));
        }
        if self.ui_state.start_fresh_train_req {
            self.ui_state.start_fresh_train_req = false;
            self.seed = self.seed.wrapping_add(1337);
            self.league = LeagueManager::new(LEAGUE_SIZE, self.seed);
            let (bc_loss, bc_acc, wr_tot, _, _) = self.league.run_sensei_bc_pretrain(2400, 5);
            self.ui_state.fighter_controllers = [
                FighterController::NeuralNet(0),
                FighterController::NeuralNet(1),
                FighterController::NeuralNet(2),
                FighterController::NeuralNet(3),
            ];
            self.ui_state.auto_save_enabled = true;
            self.ui_state.speed = SimSpeed::TurboTrain;
            self.sync_sim_fighters();
            self.show_toast(format!(
                "Started fresh 4-mage league (Vaelor/Nyxis/Kaelen/Sorin)! BC Loss {:.3} | Acc {:.0}% | WR {:.0}%",
                bc_loss,
                bc_acc * 100.0,
                wr_tot * 100.0
            ));
        }
        if self.ui_state.save_snapshot_req {
            self.ui_state.save_snapshot_req = false;
            let idx = self.ui_state.save_agent_idx.min(self.league.agents.len().saturating_sub(1));
            let raw = self.ui_state.save_model_name.trim().replace(' ', "_");
            let path = if raw.is_empty() {
                let ag = &self.league.agents[idx];
                resolve_model_path(&format!(
                    "{}_gen{}_elo{:.0}",
                    ag.name.to_lowercase(),
                    self.league.generation,
                    ag.elo
                ))
            } else {
                resolve_model_path(&raw)
            };
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model").to_string();
            let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("model.rfv2").to_string();
            let desc = self.ui_state.save_model_desc.clone();
            match self.league.save_single_model_rfv2(idx, &stem, &desc, &path) {
                Ok(_) => {
                    self.league.active_checkpoint_name = fname.clone();
                    self.refresh_single_champions();
                    self.show_toast(format!(
                        "Saved Single Model '{}' (Gen {}, {:.1}k steps, AdamW preserved)",
                        fname,
                        self.league.generation,
                        self.league.total_env_steps as f64 / 1000.0
                    ));
                }
                Err(e) => self.show_toast(format!("Save error: {e}")),
            }
        }
        if self.ui_state.save_league_req {
            self.ui_state.save_league_req = false;
            let raw = self.ui_state.save_model_name.trim().replace(' ', "_");
            let top_elo = self.league.agents[self.league.top_agent_index()].elo;
            let path = if raw.is_empty() {
                resolve_model_path(&format!(
                    "league_gen{}_elo{:.0}",
                    self.league.generation, top_elo
                ))
            } else {
                resolve_model_path(&raw)
            };
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("league").to_string();
            let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("league.rfv2").to_string();
            let desc = self.ui_state.save_model_desc.clone();
            match self.league.save_full_league_rfv2(&stem, &desc, &path) {
                Ok(_) => {
                    self.league.active_checkpoint_name = fname.clone();
                    self.refresh_single_champions();
                    self.show_toast(format!(
                        "Saved Full League '{}' ({} agents + HoF, Gen {})",
                        fname,
                        self.league.agents.len(),
                        self.league.generation
                    ));
                }
                Err(e) => self.show_toast(format!("Save league error: {e}")),
            }
        }
        if let Some(path) = self.ui_state.resume_checkpoint_req.take() {
            let reset_opt = self.ui_state.reset_optimizer_on_load;
            match self.league.load_and_resume_from_path(&path, reset_opt) {
                Ok(meta) => {
                    let fname = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("checkpoint.rfv2");
                    self.ui_state.resume_banner_meta = None;
                    self.ui_state.fighter_controllers[0] = FighterController::NeuralNet(0);
                    if self.ui_state.fighter_controllers[1] == FighterController::SenseiScript {
                        self.ui_state.fighter_controllers[1] = FighterController::NeuralNet(1);
                    }
                    self.sync_sim_fighters();
                    self.show_toast(format!(
                        "Loaded '{}' into Trainer (Gen {}, {:.1}k steps{}) — press TURBO TRAIN to continue",
                        fname,
                        meta.generation,
                        meta.total_env_steps as f64 / 1000.0,
                        if reset_opt { ", optimizer reset" } else { "" }
                    ));
                }
                Err(e) => self.show_toast(format!("Load & Resume error: {e}")),
            }
        }
        if let Some((path, slot)) = self.ui_state.assign_checkpoint_req.take() {
            match load_playable_snapshot(&path) {
                Ok(snap) => {
                    let sname = snap.name.clone();
                    let mid = if let Some(pos) = self
                        .ui_state
                        .loaded_models
                        .iter()
                        .position(|m| m.file_path.as_ref() == Some(&path))
                    {
                        self.ui_state.loaded_models[pos] = snap;
                        pos
                    } else {
                        self.ui_state.loaded_models.push(snap);
                        self.ui_state.loaded_models.len() - 1
                    };
                    self.ui_state.fighter_controllers[slot % 4] = FighterController::LoadedModel(mid);
                    self.sync_sim_fighters();
                    self.show_toast(format!(
                        "Assigned '{}' to Fighter {} (active Trainer untouched)",
                        sname,
                        slot + 1
                    ));
                }
                Err(e) => self.show_toast(format!("Assign Fighter error: {e}")),
            }
        }
        if self.ui_state.load_dialog_req {
            self.ui_state.load_dialog_req = false;
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("RuneForge Checkpoint", &["rfv2", "json", "rfmodel"])
                .pick_file()
            {
                self.ui_state.resume_checkpoint_req = Some(path);
            }
        }
        if self.ui_state.load_manual_req {
            self.ui_state.load_manual_req = false;
            let p = self.ui_state.manual_load_path.trim().to_string();
            if !p.is_empty() {
                self.ui_state.resume_checkpoint_req = Some(resolve_model_path(&p));
            }
        }
        if let Some(del_path) = self.ui_state.delete_checkpoint_req.take() {
            match std::fs::remove_file(&del_path) {
                Ok(_) => {
                    self.ui_state.checkpoint_metas = scan_checkpoints_dir("models");
                    self.show_toast(format!("Deleted {}", del_path.display()));
                }
                Err(e) => self.show_toast(format!("Delete error: {e}")),
            }
        }
        if let Some(eval_path) = self.ui_state.eval_checkpoint_req.take() {
            let mut tmp_league = LeagueManager::new(crate::rl::LEAGUE_SIZE, 42);
            match tmp_league.load_and_resume_from_path(&eval_path, false) {
                Ok(meta) => {
                    let rep = tmp_league.evaluate_top_30_matches();
                    let summary = format!(
                        "Eval30 [{}]: SenseiWR {:.1}% (L {:.1}% / R {:.1}%) | AvgSpell {:.2} | ActiveRunes {}/40 | Dmg {:.1}/{:.1}",
                        meta.name,
                        rep.sensei_wr_30 * 100.0,
                        rep.left_wr * 100.0,
                        rep.right_wr * 100.0,
                        rep.avg_spell_len,
                        rep.active_runes_count,
                        rep.mean_damage_dealt,
                        rep.mean_damage_taken
                    );
                    self.ui_state.last_eval_summary = summary.clone();
                    self.show_toast(summary);
                }
                Err(e) => self.show_toast(format!("Eval error: {e}")),
            }
        }
        if let Some((old_path, new_stem)) = self.ui_state.rename_confirm_req.take() {
            let safe = new_stem.replace(['/', '\\', ' '], "_");
            let ext = old_path.extension().and_then(|s| s.to_str()).unwrap_or("rfv2");
            let new_path = old_path.with_file_name(format!("{safe}.{ext}"));
            match std::fs::rename(&old_path, &new_path) {
                Ok(_) => {
                    self.ui_state.checkpoint_metas = scan_checkpoints_dir("models");
                    self.show_toast(format!("Renamed to {}", new_path.display()));
                }
                Err(e) => self.show_toast(format!("Rename error: {e}")),
            }
        }

        if self.ui_state.run_sensei_warmup {
            self.ui_state.run_sensei_warmup = false;
            let (bc_loss, bc_acc, wr_tot, wr_l, wr_r) = self.league.run_sensei_bc_pretrain(2400, 6);
            self.sync_sim_fighters();
            self.show_toast(format!(
                "Sensei BC Warmup done! Loss {:.3} | Acc {:.0}% | WR vs Sensei {:.0}% (L {:.0}% / R {:.0}%)",
                bc_loss, bc_acc * 100.0, wr_tot * 100.0, wr_l * 100.0, wr_r * 100.0
            ));
        }
        if self.ui_state.run_training_gen || self.ui_state.speed == SimSpeed::TurboTrain {
            self.ui_state.run_training_gen = false;
            let t0 = Instant::now();
            self.league.run_parallel_training_round(4, 180);
            let el = t0.elapsed().as_secs_f64().max(1e-4);
            self.ui_state.turbo_steps_per_sec = (4.0 * 180.0) / el;

            if self.ui_state.auto_save_enabled
                && self.ui_state.auto_save_every > 0
                && self.league.ppo_updates % self.ui_state.auto_save_every == 0
            {
                if self.league.autosave_default().is_ok() {
                    self.ui_state.checkpoint_metas = scan_checkpoints_dir("models");
                }
            }
        }
        if self.ui_state.start_live_tournament_req {
            self.ui_state.start_live_tournament_req = false;
            self.ui_state.tournament = Some(LiveTournament::start_from_league(&self.league));
            self.ui_state.tab = UiTab::Arena;
            self.spawn_current_tournament_match();
        }
        if self.ui_state.skip_tournament_match_req {
            self.ui_state.skip_tournament_match_req = false;
            if let Some(tourney) = self.ui_state.tournament.as_mut() {
                if tourney.active {
                    let tm = tourney.matches[tourney.current_match].clone();
                    let (a_won, da, db, wa, wb) =
                        self.league.fast_sim_1v1(tm.a_id, tm.b_id, self.ui_state.selected_biome);
                    tourney.record_match_result(a_won, da, db, wa, wb);
                    if tourney.active && tourney.advance_to_next_match() {
                        self.spawn_current_tournament_match();
                    }
                }
            }
        }
        if self.ui_state.sim_rest_tournament_req {
            self.ui_state.sim_rest_tournament_req = false;
            if let Some(tourney) = self.ui_state.tournament.as_mut() {
                while tourney.active {
                    let tm = tourney.matches[tourney.current_match].clone();
                    let (a_won, da, db, wa, wb) =
                        self.league.fast_sim_1v1(tm.a_id, tm.b_id, self.ui_state.selected_biome);
                    tourney.record_match_result(a_won, da, db, wa, wb);
                    if tourney.active {
                        tourney.advance_to_next_match();
                    }
                }
            }
        }
        if self.ui_state.next_tournament_match_req {
            self.ui_state.next_tournament_match_req = false;
            if let Some(tourney) = self.ui_state.tournament.as_mut() {
                if tourney.active && tourney.advance_to_next_match() {
                    self.spawn_current_tournament_match();
                }
            }
        }

        let mut spawn_next = false;
        if let Some(tourney) = self.ui_state.tournament.as_mut() {
            if tourney.active {
                let cur_done = tourney
                    .matches
                    .get(tourney.current_match)
                    .and_then(|m| m.winner_id)
                    .is_some();
                if cur_done {
                    tourney.pause_timer -= dt;
                    if tourney.pause_timer <= 0.0 && tourney.advance_to_next_match() {
                        spawn_next = true;
                    }
                } else if self.sim.round_over && self.sim.mages.len() >= 2 {
                    let a_won = self.sim.winner_team == Some(self.sim.mages[0].team)
                        || (self.sim.winner_team.is_none()
                            && self.sim.mages[0].hp >= self.sim.mages[1].hp);
                    if a_won {
                        self.ui_state.tourney_score_a += 1;
                    } else {
                        self.ui_state.tourney_score_b += 1;
                    }
                    let wins_needed = if self.ui_state.tournament_bo3 { 2 } else { 1 };
                    if self.ui_state.tourney_score_a >= wins_needed || self.ui_state.tourney_score_b >= wins_needed {
                        tourney.record_match_result(
                            self.ui_state.tourney_score_a >= self.ui_state.tourney_score_b,
                            self.sim.mages[0].damage_dealt,
                            self.sim.mages[1].damage_dealt,
                            self.sim.mages[0].weaves,
                            self.sim.mages[1].weaves,
                        );
                    } else {
                        // Next round of the SAME Bo3 series: preserve self.gru_h!
                        self.ui_state.tourney_round += 1;
                        self.seed = self.seed.wrapping_add(1);
                        let saved_h = self.gru_h;
                        self.sim = SimState::new(self.seed, ArenaMode::Tournament, self.ui_state.selected_biome);
                        self.sync_sim_fighters();
                        self.gru_h = saved_h;
                    }
                }
            }
        }
        if spawn_next {
            self.spawn_current_tournament_match();
        }

        if self.ui_state.reset_cam_req {
            self.ui_state.reset_cam_req = false;
            self.ui_state.auto_camera = true;
            self.ui_state.follow_mage = None;
            self.cam = Camera2D::default();
        }
        if let Some((jx, jy)) = self.ui_state.minimap_jump.take() {
            self.cam.x = jx;
            self.cam.y = jy;
        }
        if self.ui_state.reset_requested
            || (self.sim.round_over
                && !self
                    .ui_state
                    .tournament
                    .as_ref()
                    .map(|t| t.active)
                    .unwrap_or(false))
        {
            self.ui_state.reset_requested = false;
            self.seed = self.seed.wrapping_add(1);
            self.sim = SimState::new(
                self.seed,
                self.ui_state.selected_mode,
                self.ui_state.selected_biome,
            );
            self.sync_sim_fighters();
        }
    }

    fn render_frame(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().clamp(0.0001, 0.1);
        self.last_frame = now;
        self.fps_smooth = self.fps_smooth * 0.9 + (1.0 / dt) * 0.1;

        self.handle_ui_requests(dt);

        let (win_w, win_h) = self
            .gpu
            .as_ref()
            .map(|g| (g.config.width.max(1) as f32, g.config.height.max(1) as f32))
            .unwrap_or((1440.0, 860.0));
        let aspect = win_w / win_h;

        let is_p1 = self.ui_state.selected_mode == ArenaMode::PlayP1
            || self.ui_state.fighter_controllers[0] == FighterController::HumanP1;
        if !is_p1 && self.ui_state.tab == UiTab::Arena {
            let pan_speed = 920.0 / self.cam.zoom;
            let mut moved = false;
            if self.input.left {
                self.cam.x -= pan_speed * dt;
                moved = true;
            }
            if self.input.right {
                self.cam.x += pan_speed * dt;
                moved = true;
            }
            if self.input.up {
                self.cam.y -= pan_speed * dt;
                moved = true;
            }
            if self.input.down {
                self.cam.y += pan_speed * dt;
                moved = true;
            }
            if moved {
                self.ui_state.auto_camera = false;
                self.ui_state.follow_mage = None;
            }
        }

        let speed_mul = match self.ui_state.speed {
            SimSpeed::Pause => 0.0,
            SimSpeed::Quarter => 0.25,
            SimSpeed::Half => 0.5,
            SimSpeed::Normal => 1.0,
            SimSpeed::Double => 2.0,
            SimSpeed::FiveX => 5.0,
            SimSpeed::TurboTrain => 4.0,
        };
        let tourney_paused = self
            .ui_state
            .tournament
            .as_ref()
            .map(|t| t.active && t.pause_timer > 0.0)
            .unwrap_or(false);
        if !tourney_paused {
            self.accum += dt * speed_mul;
        }
        let max_steps = 8;
        let mut steps = 0;
        let cam_sz_now = self.cam.view_size(aspect);
        let p1_world_x = self.cam.x + ((self.input.cursor_px[0] / win_w) - 0.5) * cam_sz_now[0];
        let p1_world_y = self.cam.y + ((self.input.cursor_px[1] / win_h) - 0.5) * cam_sz_now[1];
        let prev_clashes = self.sim.beam_clashes + self.sim.spell_clashes;

        while self.accum >= crate::sim::FIXED_DT && steps < max_steps && !self.sim.round_over {
            let mut inputs = Vec::with_capacity(self.sim.mages.len());
            for i in 0..self.sim.mages.len() {
                let ctrl = self.ui_state.fighter_controllers[i % 4].clone();
                let inp = match ctrl {
                    FighterController::HumanP1 => {
                        let move_dir = (self.input.right as i8) - (self.input.left as i8);
                        let mut main_rune_action = if self.input.lmb { 1 } else { 0 };
                        let mut off_rune_action = if self.input.rmb { 1 } else { 0 };
                        if self.input.clear_req {
                            self.input.clear_req = false;
                            main_rune_action = 2;
                            off_rune_action = 2;
                        } else if let Some((is_off, act)) = self.ui_state.p1_pending_rune_act.take() {
                            if is_off {
                                off_rune_action = act;
                            } else {
                                main_rune_action = act;
                            }
                        }
                        MageInput {
                            move_dir,
                            jump: self.input.jump,
                            aim_target_x: p1_world_x.clamp(0.0, WORLD_W),
                            aim_target_y: p1_world_y.clamp(0.0, WORLD_H),
                            main_hand_cast: 0,
                            off_hand_cast: 0,
                            main_rune_action,
                            off_rune_action,
                            off_hand_mode: self.ui_state.p1_off_mode,
                        }
                    }
                    FighterController::SenseiScript => {
                        let act = sensei_action(&self.sim, i);
                        act.to_mage_input(self.sim.mages[i].x, self.sim.mages[i].y)
                    }
                    FighterController::NeuralNet(aid) => {
                        build_spatial_observation_into(&self.sim, i, false, 0, 0, &mut self.obs_scratch);
                        let mask = compute_live_action_mask(&self.sim, i);
                        let agent = &self.league.agents[aid % self.league.agents.len()];
                        let (act, _, _, h_next, _) = agent.policy.sample_action(
                            &self.obs_scratch,
                            &self.gru_h[i % 4],
                            &mask,
                            &mut self.nn_rng,
                        );
                        self.gru_h[i % 4] = h_next;
                        act.to_mage_input(self.sim.mages[i].x, self.sim.mages[i].y)
                    }
                    FighterController::LoadedModel(mid) => {
                        build_spatial_observation_into(&self.sim, i, false, 0, 0, &mut self.obs_scratch);
                        let mask = compute_live_action_mask(&self.sim, i);
                        if let Some(md) = self.ui_state.loaded_models.get(mid) {
                            let (act, _, _, h_next, _) = md.policy.sample_action(
                                &self.obs_scratch,
                                &self.gru_h[i % 4],
                                &mask,
                                &mut self.nn_rng,
                            );
                            self.gru_h[i % 4] = h_next;
                            act.to_mage_input(self.sim.mages[i].x, self.sim.mages[i].y)
                        } else {
                            MageInput::default()
                        }
                    }
                };
                inputs.push(inp);
            }
            self.sim.step_with_inputs(&inputs);
            self.accum -= crate::sim::FIXED_DT;
            steps += 1;
        }

        if self.sim.beam_clashes + self.sim.spell_clashes > prev_clashes
            && self.ui_state.speed == SimSpeed::Normal
        {
            self.cam.shake = (self.cam.shake + 8.0).min(15.0);
        }
        self.cam.shake = (self.cam.shake - dt * 32.0).max(0.0);

        if let Some(fid) = self.ui_state.follow_mage {
            if let Some(m) = self.sim.mages.get(fid) {
                if m.alive {
                    let a = (dt * 7.0).clamp(0.01, 1.0);
                    self.cam.x += (m.x - self.cam.x) * a;
                    self.cam.y += (m.y - self.cam.y) * a;
                }
            }
        } else if self.ui_state.auto_camera {
            self.cam.update_auto(&self.sim, aspect, dt);
        }
        self.cam.clamp_to_world(aspect);

        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };

        gpu.upload_terrain(&mut self.sim);
        gpu.build_scene_instances_and_lights(&self.sim);

        let cam_size = self.cam.view_size(aspect);
        let cam_rect_world = [
            self.cam.x - cam_size[0] * 0.5,
            self.cam.y - cam_size[1] * 0.5,
            cam_size[0],
            cam_size[1],
        ];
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
            texel_size: [
                1.0 / gpu.config.width.max(1) as f32,
                1.0 / gpu.config.height.max(1) as f32,
            ],
            threshold: 0.80,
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

        let mut comp_u = CompositeUniform {
            wells: [[0.0; 4]; 8],
            well_count: 0,
            bloom_intensity: 0.65,
            time: self.sim.time,
            _pad: 0.0,
        };
        for g in self.sim.gravity_wells.iter().take(8) {
            let ux = (g.x - self.cam.x) / cam_size[0] + 0.5;
            let uy = (g.y - self.cam.y) / cam_size[1] + 0.5;
            let ur = (g.radius / cam_size[0]).clamp(0.02, 0.30);
            comp_u.wells[comp_u.well_count as usize] = [ux, uy, ur, 0.85];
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
            draw_ui(
                ctx,
                &mut self.sim,
                &mut self.league,
                &mut self.ui_state,
                cam_rect_world,
                self.fps_smooth,
            );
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
                .with_title("RuneForge v2.3.0 — Destructible Collapse, 3-Layer Fluids & 40-Rune Overhaul")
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
        let mut egui_wants_ptr = false;
        let mut egui_wants_kbd = false;
        if let Some(gpu) = self.gpu.as_mut() {
            let resp = gpu.egui_winit.on_window_event(&gpu.window, &event);
            consumed = resp.consumed;
            egui_wants_ptr = gpu.egui_ctx.wants_pointer_input();
            egui_wants_kbd = gpu.egui_ctx.wants_keyboard_input();
        }

        let is_p1 = self.ui_state.selected_mode == ArenaMode::PlayP1
            || self.ui_state.fighter_controllers[0] == FighterController::HumanP1;

        match event {
            WindowEvent::CloseRequested => {
                if self.ui_state.auto_save_enabled && self.league.ppo_updates > 0 {
                    let _ = self.league.autosave_default();
                }
                self.gpu = None;
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.resize(new_size.width, new_size.height);
                }
            }
            WindowEvent::KeyboardInput { event: kev, .. } if !egui_wants_kbd => {
                let pressed = kev.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = kev.physical_key {
                    match code {
                        KeyCode::KeyA | KeyCode::ArrowLeft => self.input.left = pressed,
                        KeyCode::KeyD | KeyCode::ArrowRight => self.input.right = pressed,
                        KeyCode::KeyW | KeyCode::ArrowUp => {
                            self.input.up = pressed;
                            if is_p1 {
                                self.input.jump = pressed;
                            }
                        }
                        KeyCode::KeyS | KeyCode::ArrowDown => self.input.down = pressed,
                        KeyCode::Space => self.input.jump = pressed,
                        KeyCode::KeyR if pressed && !kev.repeat && is_p1 => {
                            self.input.clear_req = true;
                        }
                        KeyCode::Tab if pressed && !kev.repeat && is_p1 => {
                            self.ui_state.p1_weave_off_hand = !self.ui_state.p1_weave_off_hand;
                        }
                        KeyCode::KeyC if pressed && !kev.repeat => {
                            self.ui_state.reset_cam_req = true;
                        }
                        KeyCode::KeyV if pressed && !kev.repeat => {
                            self.ui_state.show_ai_vision = !self.ui_state.show_ai_vision;
                        }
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
            WindowEvent::MouseWheel { delta, .. } if !consumed && !egui_wants_ptr => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) * 0.02,
                };
                self.ui_state.auto_camera = false;
                self.ui_state.follow_mage = None;
                let (w, h) = self
                    .gpu
                    .as_ref()
                    .map(|g| (g.config.width.max(1) as f32, g.config.height.max(1) as f32))
                    .unwrap_or((1440.0, 860.0));
                let aspect = w / h;
                let old_sz = self.cam.view_size(aspect);
                let norm_x = (self.input.cursor_px[0] / w) - 0.5;
                let norm_y = (self.input.cursor_px[1] / h) - 0.5;
                let world_under_x = self.cam.x + norm_x * old_sz[0];
                let world_under_y = self.cam.y + norm_y * old_sz[1];

                self.cam.zoom = (self.cam.zoom * (1.0 + scroll * 0.14)).clamp(1.0, 2.8);
                let new_sz = self.cam.view_size(aspect);
                self.cam.x = world_under_x - norm_x * new_sz[0];
                self.cam.y = world_under_y - norm_y * new_sz[1];
                self.cam.clamp_to_world(aspect);
            }
            WindowEvent::MouseInput { state, button, .. } if !consumed && !egui_wants_ptr => {
                let pressed = state == ElementState::Pressed;
                match button {
                    MouseButton::Middle => {
                        self.cam.dragging = pressed;
                        if pressed {
                            self.ui_state.auto_camera = false;
                            self.ui_state.follow_mage = None;
                        }
                    }
                    MouseButton::Right => {
                        if is_p1 {
                            self.input.rmb = pressed;
                        } else {
                            self.cam.dragging = pressed;
                            if pressed {
                                self.ui_state.auto_camera = false;
                                self.ui_state.follow_mage = None;
                            }
                        }
                    }
                    MouseButton::Left => {
                        if is_p1 {
                            self.input.lmb = pressed;
                        } else {
                            self.cam.dragging = pressed;
                            if pressed {
                                self.ui_state.auto_camera = false;
                                self.ui_state.follow_mage = None;
                            }
                        }
                    }
                    _ => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let cur = [position.x as f32, position.y as f32];
                self.input.cursor_px = cur;
                if self.cam.dragging {
                    let (w, h) = self
                        .gpu
                        .as_ref()
                        .map(|g| (g.config.width.max(1) as f32, g.config.height.max(1) as f32))
                        .unwrap_or((1440.0, 860.0));
                    let aspect = w / h;
                    let vsz = self.cam.view_size(aspect);
                    let dx = cur[0] - self.cam.last_cursor[0];
                    let dy = cur[1] - self.cam.last_cursor[1];
                    self.cam.x -= (dx / w) * vsz[0];
                    self.cam.y -= (dy / h) * vsz[1];
                    self.cam.clamp_to_world(aspect);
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
            return;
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
