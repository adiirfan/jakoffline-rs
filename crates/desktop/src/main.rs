//! JakOffline Desktop shell on `winit` + `wgpu 30` + `holo-glass` (exact same GPU & UI
//! foundation as Holo Manga). Supports both interactive windowing and `--shot` GPU captures.

use holo_glass_platform::gpu::Gl;
use holo_glass_platform::render::{Renderer, RendererConfig};
use jak_map::MapTheme;
use jak_ui::JakApp;
use std::path::PathBuf;
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

struct CliArgs {
    db: PathBuf,
    pmtiles: PathBuf,
    model: Option<PathBuf>,
    llama_url: Option<String>,
    theme: MapTheme,
    width: u32,
    height: u32,
    shot: Option<PathBuf>,
    query: Option<String>,
    gps: Option<(f64, f64)>,
    heading: Option<f32>,
    zoom_override: Option<f64>,
    north_up: bool,
    storage_dir: Option<PathBuf>,
    guide: bool,
    db_modal: bool,
    check_db: bool,
}

fn default_desktop_storage_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("jakoffline");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".local/share/jakoffline");
    }
    PathBuf::from(".jakoffline-data")
}

fn parse_args() -> CliArgs {
    let default_data = PathBuf::from("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/data");
    let default_gguf = PathBuf::from("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/finetune/tj-qwen35-0.8b-Q4_K_M.gguf");
    let mut out = CliArgs {
        db: default_data.join("tj_offline.db"),
        pmtiles: default_data.join("jakarta.pmtiles"),
        model: if default_gguf.is_file() { Some(default_gguf) } else { None },
        llama_url: Some("http://127.0.0.1:8091".to_string()),
        theme: MapTheme::AmoledBlack,
        width: 1280,
        height: 800,
        shot: None,
        query: None,
        gps: None,
        heading: None,
        zoom_override: None,
        north_up: false,
        storage_dir: None,
        guide: false,
        db_modal: false,
        check_db: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--db" => if let Some(v) = args.next() { out.db = PathBuf::from(v); },
            "--pmtiles" => if let Some(v) = args.next() { out.pmtiles = PathBuf::from(v); },
            "--model" => if let Some(v) = args.next() { out.model = if v.is_empty() { None } else { Some(PathBuf::from(v)) }; },
            "--llama-url" => if let Some(v) = args.next() { out.llama_url = if v.is_empty() { None } else { Some(v) }; },
            "--theme" => if let Some(v) = args.next() {
                out.theme = if v.eq_ignore_ascii_case("white") || v.eq_ignore_ascii_case("light") {
                    MapTheme::PureWhite
                } else {
                    MapTheme::AmoledBlack
                };
            },
            "--width" => if let Some(v) = args.next() { if let Ok(n) = v.parse() { out.width = n; } },
            "--height" => if let Some(v) = args.next() { if let Ok(n) = v.parse() { out.height = n; } },
            "--shot" => if let Some(v) = args.next() { out.shot = Some(PathBuf::from(v)); },
            "--query" => if let Some(v) = args.next() { out.query = Some(v); },
            "--gps" => if let Some(v) = args.next() {
                if let Some((a, b)) = v.split_once(',') {
                    if let (Ok(lat), Ok(lon)) = (a.trim().parse::<f64>(), b.trim().parse::<f64>()) {
                        out.gps = Some((lat, lon));
                    }
                }
            },
            "--storage-dir" => if let Some(v) = args.next() { out.storage_dir = Some(PathBuf::from(v)); },
            "--heading" => if let Some(v) = args.next() { if let Ok(d) = v.parse::<f32>() { out.heading = Some(d); } },
            "--zoom" => if let Some(v) = args.next() { if let Ok(z) = v.parse::<f64>() { out.zoom_override = Some(z); } },
            "--north-up" => out.north_up = true,
            "--guide" | "--walk" => out.guide = true,
            "--db-modal" => out.db_modal = true,
            "--check-db" => out.check_db = true,
            _ => {}
        }
    }
    out
}

fn make_renderer(gl: &Gl) -> Renderer {
    let max_tex = holo_glass_platform::gpu::max_texture_size(gl).max(2048);
    let cfg = RendererConfig {
        image_atlas: (1024.min(max_tex), 1024.min(max_tex)),
        image_atlas_max_h: 4096.min(max_tex),
        glyph_atlas: (2048.min(max_tex), 1024.min(max_tex)),
    };
    Renderer::new(gl, cfg)
}

fn run_headless_shot(args: &CliArgs, shot_path: &PathBuf) -> Result<(), String> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|e| format!("request_adapter: {e:?}"))?;

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        .map_err(|e| format!("request_device: {e:?}"))?;

    let gl = Gl::new(device, queue, wgpu::TextureFormat::Rgba8Unorm);
    let mut renderer = make_renderer(&gl);
    renderer.set_glyph_budget(std::time::Duration::from_secs(5));
    let mut app = JakApp::new(
        &gl,
        args.db.clone(),
        args.pmtiles.clone(),
        args.model.clone(),
        args.llama_url.clone(),
        args.theme,
    )?;
    if let Some(sd) = &args.storage_dir {
        app.set_storage_dir(sd.clone());
    }
    if let Some((lat, lon)) = args.gps {
        app.set_gps(lat, lon);
    }
    if let Some(deg) = args.heading {
        app.set_heading(deg);
    }
    if args.north_up {
        app.set_nav_heading_up(false);
    }
    if let Some(q) = &args.query {
        app.run_query_sync(q);
    }
    if args.guide {
        app.save_and_guide_current_route();
        for (txt, is_id) in app.take_speech() {
            println!("[jak-voice {}] {}", if is_id { "id-ID" } else { "en-US" }, txt);
        }
    }
    if let Some(z) = args.zoom_override {
        app.set_zoom(z);
    }

    if args.db_modal {
        app.open_db_modal();
    }
    if args.check_db {
        app.trigger_db_update(false);
        app.wait_db_update(std::time::Duration::from_secs(30));
        println!("[jak-db] {}", app.db_status());
    }

    // Draw frames until async tiles & glyph atlas settle completely, then read back GPU framebuffer
    let size = (args.width, args.height);
    app.draw(&gl, &mut renderer, size, 1.0);
    app.wait_tiles(&gl);
    let _ = gl.capture_checked(size)?;
    app.draw(&gl, &mut renderer, size, 1.0);
    let rgba = gl.capture_checked(size)?;

    image::save_buffer(shot_path, &rgba, args.width, args.height, image::ColorType::Rgba8)
        .map_err(|e| format!("save png {}: {e}", shot_path.display()))?;
    println!("Saved wgpu screenshot: {} ({}x{})", shot_path.display(), args.width, args.height);
    Ok(())
}

struct DesktopRunner {
    args: CliArgs,
    window: Option<Arc<Window>>,
    surface: Option<wgpu::Surface<'static>>,
    surface_cfg: Option<wgpu::SurfaceConfiguration>,
    gl: Option<Gl>,
    renderer: Option<Renderer>,
    app: Option<JakApp>,
    cursor: (f32, f32),
}

impl ApplicationHandler for DesktopRunner {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let win = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("JakOffline — Offline Jakarta Transit AI (wgpu + holo-glass)")
                        .with_inner_size(LogicalSize::new(self.args.width as f64, self.args.height as f64)),
                )
                .expect("create window"),
        );
        let size = win.inner_size();
        let instance = wgpu::Instance::default();
        let surface = instance.create_surface(win.clone()).expect("surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
        let mut cfg = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .expect("surface default config");
        let caps = surface.get_capabilities(&adapter);
        if let Some(f) = caps.formats.iter().copied().find(|f| !f.is_srgb()) {
            cfg.format = f;
        }
        let format = cfg.format;
        surface.configure(&device, &cfg);

        let gl = Gl::new(device, queue, format);
        let mut renderer = make_renderer(&gl);
        renderer.load_fonts();
        let mut app = JakApp::new(
            &gl,
            self.args.db.clone(),
            self.args.pmtiles.clone(),
            self.args.model.clone(),
            self.args.llama_url.clone(),
            self.args.theme,
        )
        .expect("init JakApp");
        app.set_storage_dir(self.args.storage_dir.clone().unwrap_or_else(default_desktop_storage_dir));
        if let Some((lat, lon)) = self.args.gps {
            app.set_gps(lat, lon);
        }
        if let Some(deg) = self.args.heading {
            app.set_heading(deg);
        }
        if self.args.north_up {
            app.set_nav_heading_up(false);
        }
        if let Some(q) = &self.args.query {
            app.run_query(q);
        }
        if self.args.guide {
            app.save_and_guide_current_route();
        }

        win.request_redraw();
        self.window = Some(win);
        self.surface = Some(surface);
        self.surface_cfg = Some(cfg);
        self.gl = Some(gl);
        self.renderer = Some(renderer);
        self.app = Some(app);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(win) = self.window.clone() else { return };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_sz) => {
                if let (Some(surface), Some(cfg), Some(gl)) = (&self.surface, &mut self.surface_cfg, &self.gl) {
                    cfg.width = new_sz.width.max(1);
                    cfg.height = new_sz.height.max(1);
                    surface.configure(&gl.device, cfg);
                    win.request_redraw();
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor = (position.x as f32, position.y as f32);
                if let Some(app) = &mut self.app {
                    if app.on_pointer_move(self.cursor.0, self.cursor.1) {
                        win.request_redraw();
                    }
                }
            }
            WindowEvent::MouseInput { state, button: MouseButton::Left, .. } => {
                if let Some(app) = &mut self.app {
                    match state {
                        ElementState::Pressed => {
                            if app.on_pointer_down(self.cursor.0, self.cursor.1) {
                                win.request_redraw();
                            }
                        }
                        ElementState::Released => app.on_pointer_up(),
                    }
                    drain_desktop_speech(app);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let dy = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 30.0,
                };
                if let Some(app) = &mut self.app {
                    if app.on_scroll(dy) {
                        win.request_redraw();
                    }
                }
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if let Some(app) = &mut self.app {
                    let mut dirty = false;
                    match event.logical_key {
                        Key::Named(NamedKey::Enter) => dirty = app.on_enter(),
                        Key::Named(NamedKey::Backspace) => dirty = app.on_backspace(),
                        Key::Character(ref s) => {
                            for ch in s.chars() {
                                dirty |= app.on_text_input(ch);
                            }
                        }
                        _ => {}
                    }
                    if dirty {
                        win.request_redraw();
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                if let (Some(surface), Some(cfg), Some(gl), Some(renderer), Some(app)) =
                    (&self.surface, &self.surface_cfg, &self.gl, &mut self.renderer, &mut self.app)
                {
                    match surface.get_current_texture() {
                        wgpu::CurrentSurfaceTexture::Success(frame)
                        | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                            let view = frame.texture.create_view(&Default::default());
                            let scale = win.scale_factor() as f32;
                            app.draw(gl, renderer, (cfg.width, cfg.height), scale);
                            drain_desktop_speech(app);
                            gl.finish(&view, (cfg.width, cfg.height));
                            gl.queue.present(frame);
                            if renderer.wants_redraw() || app.needs_fast_redraw() {
                                win.request_redraw();
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
}

fn drain_desktop_speech(app: &mut JakApp) {
    for (txt, is_id) in app.take_speech() {
        let lang = if is_id { "id" } else { "en" };
        println!("[jak-voice {lang}] {txt}");
        let _ = std::process::Command::new("spd-say")
            .args(["-l", lang, &txt])
            .spawn();
    }
}

fn main() {
    let args = parse_args();
    if let Some(shot_path) = args.shot.clone() {
        if let Err(e) = run_headless_shot(&args, &shot_path) {
            eprintln!("Shot error: {e}");
            std::process::exit(1);
        }
        // Skip atexit/C++ static destructors so detached AI loader threads don't race teardown.
        use std::io::Write;
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
        #[cfg(unix)]
        {
            unsafe extern "C" {
                fn _exit(status: i32) -> !;
            }
            unsafe { _exit(0) }
        }
        #[cfg(not(unix))]
        std::process::exit(0);
    }

    let event_loop = EventLoop::new().expect("event loop");
    let mut runner = DesktopRunner {
        args,
        window: None,
        surface: None,
        surface_cfg: None,
        gl: None,
        renderer: None,
        app: None,
        cursor: (0.0, 0.0),
    };
    event_loop.run_app(&mut runner).expect("run app");
}
