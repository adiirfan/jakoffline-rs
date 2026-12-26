//! Android JNI + wgpu (Vulkan with automatic GLES3 fallback) shell for JakOffline.

#![cfg(target_os = "android")]

use holo_glass_platform::gpu::Gl;
use holo_glass_platform::render::{Renderer, RendererConfig};
use jak_map::MapTheme;
use jak_ui::JakApp;
use jni::objects::{JClass, JObject, JString};
use jni::sys::{jboolean, jdouble, jfloat, jint, JNI_FALSE, JNI_TRUE};
use jni::JNIEnv;
use ndk_sys::ANativeWindow;
use raw_window_handle::{
    AndroidDisplayHandle, AndroidNdkWindowHandle, RawDisplayHandle, RawWindowHandle,
};
use std::ffi::c_void;
use std::path::PathBuf;
use std::ptr::NonNull;
use std::sync::{Mutex, OnceLock};

struct AndroidState {
    data_dir: PathBuf,
    model_dir: PathBuf,
    model_path: Option<PathBuf>,
    density: f32,
    safe_top: f32,
    safe_bottom: f32,
    last_gps: Option<(f64, f64)>,
    instance: Option<wgpu::Instance>,
    adapter: Option<wgpu::Adapter>,
    surface: Option<wgpu::Surface<'static>>,
    config: Option<wgpu::SurfaceConfiguration>,
    win: Option<*mut ANativeWindow>,
    gl: Option<Gl>,
    renderer: Option<Renderer>,
    app: Option<JakApp>,
}

// SAFETY: accessed strictly under the global Mutex from Android UI/render callbacks.
unsafe impl Send for AndroidState {}

static STATE: OnceLock<Mutex<AndroidState>> = OnceLock::new();

fn state() -> &'static Mutex<AndroidState> {
    STATE.get_or_init(|| {
        Mutex::new(AndroidState {
            data_dir: PathBuf::new(),
            model_dir: PathBuf::new(),
            model_path: None,
            density: 2.75,
            safe_top: 0.0,
            safe_bottom: 0.0,
            last_gps: None,
            instance: None,
            adapter: None,
            surface: None,
            config: None,
            win: None,
            gl: None,
            renderer: None,
            app: None,
        })
    })
}

fn create_surface(instance: &wgpu::Instance, win: *mut ANativeWindow) -> Result<wgpu::Surface<'static>, String> {
    let nn = NonNull::new(win.cast::<c_void>()).ok_or("null ANativeWindow")?;
    let target = wgpu::SurfaceTargetUnsafe::RawHandle {
        raw_display_handle: Some(RawDisplayHandle::Android(AndroidDisplayHandle::new())),
        raw_window_handle: RawWindowHandle::AndroidNdk(AndroidNdkWindowHandle::new(nn)),
    };
    unsafe { instance.create_surface_unsafe(target) }.map_err(|e| format!("create_surface: {e}"))
}

fn configure_surface(
    adapter: &wgpu::Adapter,
    device: &wgpu::Device,
    surface: &wgpu::Surface<'_>,
    w: u32,
    h: u32,
    preferred: Option<wgpu::TextureFormat>,
) -> Result<wgpu::SurfaceConfiguration, String> {
    let mut cfg = surface
        .get_default_config(adapter, w.max(1), h.max(1))
        .ok_or("surface default config failed")?;
    let caps = surface.get_capabilities(adapter);
    cfg.format = preferred
        .filter(|f| caps.formats.contains(f))
        .or_else(|| {
            [wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureFormat::Bgra8Unorm]
                .into_iter()
                .find(|f| caps.formats.contains(f))
        })
        .unwrap_or_else(|| cfg.format.remove_srgb_suffix());
    cfg.present_mode = wgpu::PresentMode::Fifo;
    cfg.desired_maximum_frame_latency = 2;
    surface.configure(device, &cfg);
    Ok(cfg)
}

fn try_init_wgpu(
    backends: wgpu::Backends,
    win: *mut ANativeWindow,
    w: u32,
    h: u32,
) -> Result<(wgpu::Instance, wgpu::Adapter, wgpu::Surface<'static>, wgpu::SurfaceConfiguration, Gl), String> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    desc.flags |= wgpu::InstanceFlags::DISCARD_HAL_LABELS;
    desc.backend_options.gl.debug_fns = wgpu::GlDebugFns::Disabled;
    let instance = wgpu::Instance::new(desc);
    let surface = create_surface(&instance, win)?;
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: Some(&surface),
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|e| format!("request_adapter: {e:?}"))?;
    let info = adapter.get_info();
    // Skip legacy Adreno 5xx Vulkan 1.0 drivers (Android 7/8) in favor of wgpu GLES3
    if info.backend == wgpu::Backend::Vulkan && info.name.contains("Adreno") && (info.name.contains("530") || info.name.contains("540") || info.name.contains("512") || info.name.contains("510")) && info.driver_info.is_empty() {
        return Err("legacy Adreno 5xx Vulkan 1.0 -> fallback to GLES3".to_string());
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        .map_err(|e| format!("request_device: {e:?}"))?;
    let cfg = configure_surface(&adapter, &device, &surface, w, h, None)?;
    let gl = Gl::new(device, queue, cfg.format);
    log::info!("JakOffline Android wgpu ready: {} ({:?}, {}x{})", info.name, info.backend, cfg.width, cfg.height);
    Ok((instance, adapter, surface, cfg, gl))
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_jakoffline_app_MainActivity_nativeInit(
    mut env: JNIEnv,
    _cls: JClass,
    data_dir: JString,
    model_path: JString,
    density: jfloat,
    safe_top: jfloat,
    safe_bottom: jfloat,
) {
    android_logger::init_once(
        android_logger::Config::default()
            .with_max_level(log::LevelFilter::Info)
            .with_tag("JakOffline"),
    );
    let dir_s: String = env.get_string(&data_dir).map(|s| s.into()).unwrap_or_default();
    let model_s: String = env.get_string(&model_path).map(|s| s.into()).unwrap_or_default();
    let mut st = state().lock().unwrap();
    st.data_dir = PathBuf::from(dir_s);
    st.model_path = if model_s.is_empty() { None } else { Some(PathBuf::from(model_s)) };
    st.density = density.max(1.0);
    st.safe_top = safe_top.max(0.0);
    st.safe_bottom = safe_bottom.max(0.0);
    let (top, bottom) = (st.safe_top, st.safe_bottom);
    if let Some(app) = &mut st.app {
        app.set_safe_insets(top, bottom);
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_jakoffline_app_MainActivity_nativeSetModelDir(
    mut env: JNIEnv,
    _cls: JClass,
    model_dir: JString,
) {
    let dir_s: String = env.get_string(&model_dir).map(|s| s.into()).unwrap_or_default();
    if dir_s.is_empty() {
        return;
    }
    let p = PathBuf::from(dir_s);
    let mut st = state().lock().unwrap();
    st.model_dir = p.clone();
    if let Some(app) = &mut st.app {
        app.set_model_download_dir(p);
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_jakoffline_app_MainActivity_nativeSurfaceCreated(
    env: JNIEnv,
    _cls: JClass,
    surface_obj: JObject,
) {
    let win = unsafe { ndk_sys::ANativeWindow_fromSurface(env.get_raw(), surface_obj.as_raw()) };
    if win.is_null() {
        log::error!("ANativeWindow_fromSurface returned null");
        return;
    }
    let (w, h) = unsafe {
        (
            ndk_sys::ANativeWindow_getWidth(win).max(1) as u32,
            ndk_sys::ANativeWindow_getHeight(win).max(1) as u32,
        )
    };
    let mut st = state().lock().unwrap();
    if let Some(old_win) = st.win.take() {
        st.surface = None;
        unsafe { ndk_sys::ANativeWindow_release(old_win) };
    }

    if st.gl.is_some() {
        // Reattach existing wgpu Device & atlases to new ANativeWindow
        let inst = st.instance.as_ref().unwrap();
        let adp = st.adapter.as_ref().unwrap();
        let gl = st.gl.as_ref().unwrap();
        let pref = st.config.as_ref().map(|c| c.format);
        match create_surface(inst, win).and_then(|s| {
            let cfg = configure_surface(adp, &gl.device, &s, w, h, pref)?;
            Ok((s, cfg))
        }) {
            Ok((s, cfg)) => {
                st.surface = Some(s);
                st.config = Some(cfg);
                st.win = Some(win);
            }
            Err(e) => {
                log::error!("Surface resume failed: {e}");
                unsafe { ndk_sys::ANativeWindow_release(win) };
            }
        }
        return;
    }

    let init = try_init_wgpu(wgpu::Backends::VULKAN, win, w, h)
        .or_else(|e| {
            log::warn!("Vulkan init failed ({e}), trying GLES3");
            try_init_wgpu(wgpu::Backends::GL, win, w, h)
        });
    match init {
        Ok((instance, adapter, surface, cfg, gl)) => {
            let max_tex = holo_glass_platform::gpu::max_texture_size(&gl).max(2048);
            let rcfg = RendererConfig {
                image_atlas: (1024.min(max_tex), 1024.min(max_tex)),
                image_atlas_max_h: 4096.min(max_tex),
                glyph_atlas: (2048.min(max_tex), 1024.min(max_tex)),
            };
            let mut renderer = Renderer::new(&gl, rcfg);
            renderer.load_fonts();
            let db_path = st.data_dir.join("tj_offline.db");
            let pm_path = st.data_dir.join("jakarta.pmtiles");
            let model_path = st.model_path.clone();
            match JakApp::new(&gl, db_path, pm_path, model_path, None, MapTheme::AmoledBlack) {
                Ok(mut app) => {
                    app.set_safe_insets(st.safe_top, st.safe_bottom);
                    app.set_native_composer(true);
                    app.set_storage_dir(st.data_dir.clone());
                    let mdir = if !st.model_dir.as_os_str().is_empty() {
                        st.model_dir.clone()
                    } else {
                        st.data_dir.clone()
                    };
                    app.set_model_download_dir(mdir);
                    if let Some((lat, lon)) = st.last_gps {
                        app.set_gps(lat, lon);
                    }
                    st.app = Some(app);
                    st.renderer = Some(renderer);
                    st.gl = Some(gl);
                    st.instance = Some(instance);
                    st.adapter = Some(adapter);
                    st.surface = Some(surface);
                    st.config = Some(cfg);
                    st.win = Some(win);
                    log::info!("JakOffline app initialized successfully!");
                }
                Err(e) => {
                    log::error!("Failed to open offline assets: {e}");
                    unsafe { ndk_sys::ANativeWindow_release(win) };
                }
            }
        }
        Err(e) => {
            log::error!("All wgpu backends failed: {e}");
            unsafe { ndk_sys::ANativeWindow_release(win) };
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_jakoffline_app_MainActivity_nativeSurfaceChanged(
    _env: JNIEnv,
    _cls: JClass,
    w: jint,
    h: jint,
) {
    let mut st = state().lock().unwrap();
    let (w, h) = (w.max(1) as u32, h.max(1) as u32);
    let AndroidState { surface, config, gl, .. } = &mut *st;
    if let (Some(surface), Some(cfg), Some(gl)) = (surface.as_ref(), config.as_mut(), gl.as_ref()) {
        cfg.width = w;
        cfg.height = h;
        surface.configure(&gl.device, cfg);
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_jakoffline_app_MainActivity_nativeSurfaceDestroyed(
    _env: JNIEnv,
    _cls: JClass,
) {
    let mut st = state().lock().unwrap();
    if let Some(gl) = &st.gl {
        let _ = gl.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    }
    st.surface = None;
    if let Some(win) = st.win.take() {
        unsafe { ndk_sys::ANativeWindow_release(win) };
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_jakoffline_app_MainActivity_nativeDraw(
    _env: JNIEnv,
    _cls: JClass,
) -> jboolean {
    let mut st = state().lock().unwrap();
    let density = st.density;
    let AndroidState { surface, config, gl, renderer, app, .. } = &mut *st;
    let (Some(surface), Some(cfg), Some(gl), Some(renderer), Some(app)) =
        (surface.as_ref(), config.as_ref(), gl.as_ref(), renderer.as_mut(), app.as_mut())
    else {
        return JNI_FALSE;
    };
    match surface.get_current_texture() {
        wgpu::CurrentSurfaceTexture::Success(frame) | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
            let view = frame.texture.create_view(&Default::default());
            app.draw(gl, renderer, (cfg.width, cfg.height), density);
            gl.finish(&view, (cfg.width, cfg.height));
            gl.queue.present(frame);
            if renderer.wants_redraw() || app.needs_fast_redraw() { JNI_TRUE } else { JNI_FALSE }
        }
        _ => JNI_FALSE,
    }
}

/// Polls the background AI worker without submitting any wgpu GPU frames (zero GPU contention with OpenCL/Vulkan LLM).
/// Returns: 2 = new AI result/status arrived (redraw now), 1 = still loading/thinking (keep polling), 0 = idle.
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_jakoffline_app_MainActivity_nativePollAi(
    _env: JNIEnv,
    _cls: JClass,
) -> jint {
    let mut st = state().lock().unwrap();
    let Some(app) = st.app.as_mut() else { return 0 };
    if app.poll_ai_only() {
        2
    } else if app.is_ai_busy() {
        1
    } else {
        0
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_jakoffline_app_MainActivity_nativeTouch(
    _env: JNIEnv,
    _cls: JClass,
    action: jint,
    x: jfloat,
    y: jfloat,
) -> jboolean {
    let mut st = state().lock().unwrap();
    let Some(app) = st.app.as_mut() else { return JNI_FALSE };
    match action {
        0 => { app.on_pointer_down(x, y); }
        1 => { app.on_pointer_move(x, y); }
        _ => { app.on_pointer_up(); }
    }
    if app.take_prompt_request() { JNI_TRUE } else { JNI_FALSE }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_jakoffline_app_MainActivity_nativeCancelDrag(
    _env: JNIEnv,
    _cls: JClass,
) {
    let mut st = state().lock().unwrap();
    if let Some(app) = st.app.as_mut() {
        app.cancel_drag();
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_jakoffline_app_MainActivity_nativePinch(
    _env: JNIEnv,
    _cls: JClass,
    scale_factor: jfloat,
    fx: jfloat,
    fy: jfloat,
) {
    let mut st = state().lock().unwrap();
    if let Some(app) = st.app.as_mut() {
        app.on_pinch_at(scale_factor, fx, fy);
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_jakoffline_app_MainActivity_nativeSetGps(
    _env: JNIEnv,
    _cls: JClass,
    lat: jdouble,
    lon: jdouble,
) {
    let mut st = state().lock().unwrap();
    st.last_gps = Some((lat, lon));
    if let Some(app) = st.app.as_mut() {
        app.set_gps(lat, lon);
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_jakoffline_app_MainActivity_nativeSetHeading(
    _env: JNIEnv,
    _cls: JClass,
    heading_deg: jfloat,
) -> jboolean {
    let mut st = state().lock().unwrap();
    if let Some(app) = st.app.as_mut() {
        app.set_heading(heading_deg);
        return if app.has_walk_nav() { JNI_TRUE } else { JNI_FALSE };
    }
    JNI_FALSE
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_jakoffline_app_MainActivity_nativeTakeSpeech<'local>(
    env: JNIEnv<'local>,
    _cls: JClass<'local>,
) -> JString<'local> {
    let mut st = state().lock().unwrap();
    let payload = if let Some(app) = st.app.as_mut() {
        let items = app.take_speech();
        items
            .into_iter()
            .map(|(txt, is_id)| format!("{}|{}", if is_id { "id" } else { "en" }, txt.replace('\n', " ")))
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        String::new()
    };
    env.new_string(payload).unwrap_or_else(|_| env.new_string("").unwrap())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_jakoffline_app_MainActivity_nativeSetKeyboardInset(
    _env: JNIEnv,
    _cls: JClass,
    inset_px: jfloat,
) {
    let mut st = state().lock().unwrap();
    if let Some(app) = st.app.as_mut() {
        app.set_keyboard_inset(inset_px);
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_jakoffline_app_MainActivity_nativeIsDarkTheme(
    _env: JNIEnv,
    _cls: JClass,
) -> jboolean {
    let st = state().lock().unwrap();
    let dark = st.app.as_ref().map(|a| a.theme() == MapTheme::AmoledBlack).unwrap_or(true);
    if dark { JNI_TRUE } else { JNI_FALSE }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_jakoffline_app_MainActivity_nativeIsNavMode(
    _env: JNIEnv,
    _cls: JClass,
) -> jboolean {
    let st = state().lock().unwrap();
    let nav = st.app.as_ref().map(|a| a.is_nav_mode()).unwrap_or(false);
    if nav { JNI_TRUE } else { JNI_FALSE }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_jakoffline_app_MainActivity_nativeRunQuery(
    mut env: JNIEnv,
    _cls: JClass,
    query: JString,
) {
    let q: String = env.get_string(&query).map(|s| s.into()).unwrap_or_default();
    if q.trim().is_empty() {
        return;
    }
    let mut st = state().lock().unwrap();
    if let Some(app) = st.app.as_mut() {
        app.run_query(&q);
    }
}
