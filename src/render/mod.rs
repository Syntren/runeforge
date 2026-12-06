use crate::sim::{
    ArenaMode, Biome, Material, SimState, TimeOfDay, GRID_H, GRID_W, WORLD_H, WORLD_W,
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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    cam_pos: [f32; 2],
    cam_size: [f32; 2],
    world_size: [f32; 2],
    time: f32,
    tod: f32,
}

pub struct Camera2D {
    pub x: f32,
    pub y: f32,
    pub zoom: f32,
    pub dragging: bool,
    pub last_cursor: [f32; 2],
}

impl Default for Camera2D {
    fn default() -> Self {
        Self {
            x: WORLD_W * 0.5,
            y: WORLD_H * 0.55,
            zoom: 1.0,
            dragging: false,
            last_cursor: [0.0, 0.0],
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
        let span = (max_x - min_x + 700.0).max((max_y - min_y + 450.0) * 1.8);
        let target_zoom = (WORLD_W / span).clamp(0.95, 2.2);
        let alpha = (dt * 4.5).clamp(0.01, 1.0);
        self.x += (target_x - self.x) * alpha;
        self.y += (target_y - self.y) * alpha;
        self.zoom += (target_zoom - self.zoom) * alpha;
    }
}

struct GpuState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    arena_pipeline: wgpu::RenderPipeline,
    camera_buf: wgpu::Buffer,
    terrain_tex: wgpu::Texture,
    arena_bind_group: wgpu::BindGroup,
    terrain_rgba: Vec<u8>,
    egui_ctx: egui::Context,
    egui_winit: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
}

impl GpuState {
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
                required_limits: wgpu::Limits::downlevel_webgl2_defaults()
                    .using_resolution(adapter.limits()),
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

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("arena_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("arena.wgsl").into()),
        });

        let camera_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera_uniform"),
            size: std::mem::size_of::<CameraUniform>() as u64,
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

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
            ],
        });

        let arena_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("arena_bg"),
            layout: &bind_group_layout,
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
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("arena_pl"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let arena_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("arena_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_main",
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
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
            camera_buf,
            terrain_tex,
            arena_bind_group,
            terrain_rgba: vec![0u8; GRID_W * GRID_H * 4],
            egui_ctx,
            egui_winit,
            egui_renderer,
        })
    }

    fn upload_terrain(&mut self, sim: &SimState) {
        for (i, &mat) in sim.terrain.cells.iter().enumerate() {
            let off = i * 4;
            let rgba: [u8; 4] = match mat {
                Material::Empty => [0, 0, 0, 0],
                Material::Soil => [118, 86, 62, 255],
                Material::Stone => [102, 108, 122, 255],
                Material::Bedrock => [48, 52, 64, 255],
                Material::Ice => [140, 215, 245, 255],
                Material::Metal => [155, 165, 180, 255],
                Material::Wood => [138, 92, 48, 255],
                Material::CorrodedStone => [92, 128, 72, 255],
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

    fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.device, &self.config);
        }
    }
}

struct RuneForgeApp {
    seed: u64,
    sim: SimState,
    cam: Camera2D,
    ui_state: UiState,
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
            cam: Camera2D::default(),
            ui_state: UiState::default(),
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

        if self.ui_state.reset_requested {
            self.ui_state.reset_requested = false;
            self.sim = SimState::new(
                self.seed,
                self.ui_state.selected_mode,
                self.ui_state.selected_biome,
            );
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
        while self.accum >= crate::sim::FIXED_DT && steps < max_steps {
            self.sim.step();
            self.accum -= crate::sim::FIXED_DT;
            steps += 1;
        }

        if self.ui_state.auto_camera {
            self.cam.update_auto(&self.sim, dt);
        }

        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };

        gpu.upload_terrain(&self.sim);
        let aspect = gpu.config.width as f32 / gpu.config.height.max(1) as f32;
        let cam_size = self.cam.view_size(aspect);
        let tod = match self.sim.time_of_day {
            TimeOfDay::Day => 0.0,
            TimeOfDay::Dusk => 1.0,
            TimeOfDay::Night => 2.0,
        };
        let uniform = CameraUniform {
            cam_pos: [self.cam.x, self.cam.y],
            cam_size,
            world_size: [WORLD_W, WORLD_H],
            time: self.sim.time,
            tod,
        };
        gpu.queue
            .write_buffer(&gpu.camera_buf, 0, bytemuck::bytes_of(&uniform));

        let output = match gpu.surface.get_current_texture() {
            Ok(tex) => tex,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                gpu.surface.configure(&gpu.device, &gpu.config);
                return;
            }
            Err(_) => return,
        };
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let raw_input = gpu.egui_winit.take_egui_input(&gpu.window);
        let full_output = gpu.egui_ctx.run(raw_input, |ctx| {
            draw_ui(ctx, &mut self.sim, &mut self.ui_state, self.fps_smooth);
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
                label: Some("arena_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.04,
                            g: 0.05,
                            b: 0.09,
                            a: 1.0,
                        }),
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
        }

        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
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
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Middle,
                ..
            } if !consumed => {
                self.cam.dragging = state == ElementState::Pressed;
                if self.cam.dragging {
                    self.ui_state.auto_camera = false;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let cur = [position.x as f32, position.y as f32];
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
