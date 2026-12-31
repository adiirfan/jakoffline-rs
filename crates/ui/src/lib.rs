//! Shared JakOffline UI built directly on Holo Manga's `holo-glass` + `wgpu` engine.
//!
//! - Clean Chat-first interface (zero preset bloat, real scrollable conversation thread with
//!   user & AI bubbles, inline Option 1/2/3 cards + transit timeline, pinned bottom composer).
//! - Stateful active filter pills (`Cheaper`, `Bus Only`, `Reverse`, `Other`) with unmistakable
//!   active styling and sensible bottleneck-aware alternative routing.
//! - Async multi-threaded PMTiles + `tiny-skia` tile worker pool with instant parent-tile
//!   fallback and deep street-level zoom up to z=18.5 (512px crisp z14 overzoom).
//! - Dedicated background AI worker running fine-tuned `Qwen3.5-0.8B` GGUF in-process via
//!   static `llama.cpp` (Metal / Vulkan / BLAS / CPU) without ever blocking 60-120 FPS rendering.

mod guidance;
mod updater;

use guidance::{
    delete_trip_state, load_trip_state, save_trip_state, SavedTripGuidance,
};
use updater::{
    format_age, has_any_ai_installed, has_modular_ai_installed, interval_label, is_update_due,
    load_ai_state, load_prefs, save_prefs, spawn_db_update_check, spawn_model_download,
    DbUpdateEvent, DbUpdatePrefs, ModelDownloadEvent, INTERVAL_OPTIONS,
};
use std::sync::atomic::{AtomicBool, Ordering};
use holo_glass_draw::batch::Batch;
use holo_glass_draw::glass::Live;
use holo_glass_draw::{Rect, Rgba};
use holo_glass_platform::fonts::Weight;
use holo_glass_platform::gpu::{self, Gl, PageDraw, PageTile};
use holo_glass_platform::render::Renderer;
use jak_llm::{AssistantTurn, LocalAssistant, RouteFilters};
use jak_map::{
    lat_to_world_y, lon_to_world_x, nav_project_point, parse_hex_color, rasterize_route_overlay,
    MapEngine, MapTheme, NavFrameParams, PlaceLabel, RasterTile, TileKey,
};
use jak_router::{AccessProfile, RouteOption, RouteResponse, TariffMode, TransitRouter};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const MAX_CACHED_TILES: usize = 96;
const MIN_ZOOM: f64 = 9.4;
const MAX_ZOOM: f64 = 20.2;

fn tile_px_for_zoom(z: u8) -> u32 {
    if z >= 19 { 640 } else { 512 }
}

#[derive(Clone, Debug)]
pub enum Action {
    ToggleTheme,
    ZoomIn,
    ZoomOut,
    FitRoute,
    CenterGps,
    SaveAndGuide,
    EnterNavMode,
    ExitNavMode,
    ToggleNavHeadingUp,
    NavRecenter,
    GuidePrevStep,
    GuideNextStep,
    ToggleGuideMute,
    DeleteSavedTrip,
    ToggleOther,
    ToggleCheaper,
    ToggleBusOnly,
    ToggleSeatFirst,
    ToggleReverse,
    ToggleTariffSim,
    SetAccessProfile(AccessProfile),
    ClearChat,
    SelectOption(usize),
    FocusInput,
    SubmitInput,
    ToggleDbModal,
    CloseDbModal,
    CheckDbUpdateNow,
    SetDbInterval(u32),
    StartModelDownload,
    CancelModelDownload,
}

struct HitBox {
    rect: Rect,
    action: Action,
}

struct CachedTile {
    gpu_tile: PageTile,
    labels: Vec<PlaceLabel>,
}

#[derive(Clone, Copy)]
struct OverlayAnchor {
    center_lon: f64,
    center_lat: f64,
    zoom: f64,
    map_w: f32,
    map_h: f32,
    theme: MapTheme,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ChatMsg {
    is_user: bool,
    text: String,
    meta: String,
    route: Option<RouteResponse>,
}

enum AiReq {
    Query { seq: u64, text: String },
    ApplyFilters { seq: u64, filters: RouteFilters, label: String },
    SyncFilters(RouteFilters),
    SetGpsOrigin(String),
    RestoreRoute(RouteResponse),
    ReloadDb(PathBuf),
    LoadModel(PathBuf),
    AttachModel { path: PathBuf, llm: jak_llm::llama_ffi::EmbeddedLlm },
    ModelLoadFailed,
    ReloadLora {
        base_path: PathBuf,
        lora_path: PathBuf,
        medusa_path: Option<PathBuf>,
    },
    ClearChat,
}

enum AiResp {
    EngineStatus(String),
    Turn { seq: u64, turn: AssistantTurn },
}

/// Set low/utility thread QoS for background model loading so it never pegs P-cores or starves UI/GPU.
fn set_background_loader_qos() {
    #[cfg(any(target_os = "ios", target_os = "macos"))]
    {
        // QOS_CLASS_UTILITY = 0x11
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        unsafe {
            let _ = pthread_set_qos_class_self_np(0x11, 0);
        }
    }
    #[cfg(target_os = "android")]
    {
        // PRIO_PROCESS = 0, nice = 8 (never inheriting render thread nice=-8!)
        unsafe extern "C" {
            fn setpriority(which: i32, who: u32, prio: i32) -> i32;
        }
        unsafe {
            let _ = setpriority(0, 0, 8);
        }
    }
}

fn spawn_ai_loader(model_path: PathBuf, ai_tx: Sender<AiReq>, ai_resp_tx: Sender<AiResp>) {
    let _ = ai_resp_tx.send(AiResp::EngineStatus("Qwen3.5-0.8B • Loading".to_string()));
    let _ = std::thread::Builder::new()
        .name("jak-ai-loader".to_string())
        .spawn(move || {
            set_background_loader_qos();
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                LocalAssistant::load_and_warm_model(&model_path)
            }));
            match res {
                Ok(Ok(llm)) => {
                    let _ = ai_tx.send(AiReq::AttachModel { path: model_path, llm });
                }
                Ok(Err(e)) => {
                    eprintln!("[jak-ui] async model load failed: {e}");
                    let _ = ai_tx.send(AiReq::ModelLoadFailed);
                }
                Err(_) => {
                    eprintln!("[jak-ui] async model loader panicked — falling back to Local Router");
                    let _ = ai_tx.send(AiReq::ModelLoadFailed);
                }
            }
        });
}

struct TileQueue {
    stack: Vec<TileKey>, // LIFO so newest zoom level rasterizes first
    shutdown: bool,
}

struct NavJob {
    seq: u64,
    width: u32,
    height: u32,
    res_scale: f64,
    ui_scale: f32,
    fast_mode: bool,
    center_lon: f64,
    center_lat: f64,
    zoom: f64,
    anchor_x_frac: f64,
    anchor_y_frac: f64,
    map_rotation_deg: f64,
    user_coord: [f64; 2],
    user_heading_deg: f32,
    theme: MapTheme,
    route_opt: Option<RouteOption>,
    walk_poly: Option<Vec<[f64; 2]>>,
}

struct NavResult {
    seq: u64,
    width: u32,
    height: u32,
    center_lon: f64,
    center_lat: f64,
    zoom: f64,
    map_rotation_deg: f64,
    fast_mode: bool,
    rgba: Vec<u8>,
}

struct NavWorkerQueue {
    pending: Option<NavJob>, // 1-slot latest-wins queue: zero backlog during fast pinch/pan!
    shutdown: bool,
}

#[allow(dead_code)]
struct Palette {
    bg: Rgba,
    surface: Rgba,
    surface_2: Rgba,
    user_bubble: Rgba,
    border: Rgba,
    border_strong: Rgba,
    text: Rgba,
    muted: Rgba,
    glass_tint: [f32; 4],
    btn_bg: Rgba,
    btn_text: Rgba,
    green_bg: Rgba,
    green_text: Rgba,
    amber_bg: Rgba,
    amber_text: Rgba,
    label_text: Rgba,
    label_halo: Rgba,
}

fn palette_for(theme: MapTheme) -> Palette {
    match theme {
        MapTheme::AmoledBlack => Palette {
            bg: Rgba::hex(0x000000),
            surface: Rgba::hex(0x0B0B0D),
            surface_2: Rgba::hex(0x161619),
            user_bubble: Rgba::hex(0x1F2026),
            border: Rgba::hex(0x27272C),
            border_strong: Rgba::hex(0xFFFFFF),
            text: Rgba::hex(0xFFFFFF),
            muted: Rgba::hex(0x9A9AA4),
            glass_tint: [0.02, 0.02, 0.02, 0.72],
            btn_bg: Rgba::hex(0xFFFFFF),
            btn_text: Rgba::hex(0x000000),
            green_bg: Rgba::hex(0x064E3B).with_alpha(0.55),
            green_text: Rgba::hex(0x34D399),
            amber_bg: Rgba::hex(0x78350F).with_alpha(0.60),
            amber_text: Rgba::hex(0xFBBF24),
            label_text: Rgba::hex(0xD4D4D8).with_alpha(0.90),
            label_halo: Rgba::hex(0x000000).with_alpha(0.85),
        },
        MapTheme::PureWhite => Palette {
            bg: Rgba::hex(0xFFFFFF),
            surface: Rgba::hex(0xF8F9FB),
            surface_2: Rgba::hex(0xEFF1F5),
            user_bubble: Rgba::hex(0x111317),
            border: Rgba::hex(0xDFE3EA),
            border_strong: Rgba::hex(0x0A0A0A),
            text: Rgba::hex(0x0A0A0A),
            muted: Rgba::hex(0x646B76),
            glass_tint: [0.98, 0.98, 0.99, 0.78],
            btn_bg: Rgba::hex(0x0A0A0A),
            btn_text: Rgba::hex(0xFFFFFF),
            green_bg: Rgba::hex(0xDCFCE7),
            green_text: Rgba::hex(0x047857),
            amber_bg: Rgba::hex(0xFEF3C7),
            amber_text: Rgba::hex(0xB45309),
            label_text: Rgba::hex(0x27272A).with_alpha(0.90),
            label_halo: Rgba::hex(0xFFFFFF).with_alpha(0.90),
        },
    }
}

fn fmt_rp(v: i64) -> String {
    let s = v.to_string();
    let mut out = String::new();
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    format!("Rp {}", out.chars().rev().collect::<String>())
}

fn badge_text_color(r: u8, g: u8, b: u8) -> Rgba {
    let lum = 0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32;
    if lum > 170.0 {
        Rgba::hex(0x0A0A0A)
    } else {
        Rgba::hex(0xFFFFFF)
    }
}

fn wrap_lines(renderer: &mut Renderer, text: &str, em: f32, max_w: f32, weight: Weight) -> Vec<String> {
    let mut lines = Vec::new();
    for para in text.split('\n') {
        let mut cur = String::new();
        for word in para.split_whitespace() {
            let cand = if cur.is_empty() {
                word.to_string()
            } else {
                format!("{cur} {word}")
            };
            if !cur.is_empty() && renderer.measure(&cand, em, max_w * 2.0, weight) > max_w {
                lines.push(cur);
                cur = word.to_string();
            } else {
                cur = cand;
            }
        }
        if !cur.is_empty() {
            lines.push(cur);
        }
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

pub struct JakApp {
    pub router: TransitRouter,
    pub map_engine: Arc<MapEngine>,
    pub theme: MapTheme,

    // Map camera state (smooth zoom easing + focal pinch up to z=18.5)
    pub center_lon: f64,
    pub center_lat: f64,
    pub zoom: f64,
    target_zoom: f64,
    last_camera_move: Instant,
    pub gps_coord: Option<[f64; 2]>,
    pub gps_nearest_label: Option<String>,
    pub gps_live: bool,
    pub heading_deg: Option<f32>,
    storage_dir: Option<PathBuf>,
    db_path: PathBuf,
    db_prefs: DbUpdatePrefs,
    db_modal_open: bool,
    db_checking: bool,
    db_status_msg: String,
    db_last_auto_poll: Instant,
    db_tx: Sender<DbUpdateEvent>,
    db_rx: Receiver<DbUpdateEvent>,
    model_download_dir: Option<PathBuf>,
    model_downloading: bool,
    model_dl_bytes: u64,
    model_dl_total: u64,
    model_dl_status: String,
    model_dl_cancel: Arc<AtomicBool>,
    model_tx: Sender<ModelDownloadEvent>,
    model_rx: Receiver<ModelDownloadEvent>,
    saved_trip: Option<SavedTripGuidance>,
    speech_queue: VecDeque<(String, bool)>,

    // Google Maps–style Full-Screen Navigation Mode state
    nav_mode: bool,
    nav_heading_up: bool,
    nav_follow_user: bool,
    nav_smooth_heading: Option<f32>,
    nav_tile: Option<(u32, u32, PageTile)>,
    nav_last_sig: Option<(u32, u32, i64, i64, i32, i32, i32, bool, bool, usize)>,
    nav_anchor: Option<(f64, f64, f64, f64)>,
    nav_last_raster: Instant,
    nav_fast_rendered: bool,
    nav_dispatched_gen: u64,
    nav_completed_gen: u64,
    nav_dirty: bool,
    nav_queue: Arc<(Mutex<NavWorkerQueue>, Condvar)>,
    nav_rx: Receiver<NavResult>,
    last_dp: f32,

    // Safe area & keyboard insets in physical pixels
    pub safe_top: f32,
    pub safe_bottom: f32,
    pub keyboard_inset: f32,
    pub native_composer: bool,

    // Chat thread & active route/filter state
    pub input_text: String,
    pub input_focused: bool,
    pub prompt_requested: bool,
    pub ai_badge: String,
    pub ai_thinking: bool,
    ai_query_seq: u64,
    ai_pending_seq: Option<u64>,
    ai_thinking_since: Option<Instant>,
    ai_last_query_text: String,
    ai_last_gps_token: Option<String>,
    pub filters: RouteFilters,
    chat: Vec<ChatMsg>,
    pub current_route: Option<RouteResponse>,
    pub selected_opt: usize,
    chat_scroll_y: f32,
    chat_max_scroll: f32,
    chat_auto_bottom: bool,

    // Async AI worker channel
    ai_tx: Sender<AiReq>,
    ai_rx: Receiver<AiResp>,

    // Async background PMTiles rasterizer pool
    tile_queue: Arc<(Mutex<TileQueue>, Condvar)>,
    tile_rx: Receiver<(TileKey, RasterTile)>,
    tiles_in_flight: HashSet<TileKey>,

    // GPU tile cache & world-anchored route overlay
    page_draw: PageDraw,
    tile_cache: HashMap<TileKey, CachedTile>,
    tile_lru: VecDeque<TileKey>,
    overlay_tile: Option<(u32, u32, PageTile)>,
    overlay_anchor: Option<OverlayAnchor>,
    overlay_force_rebuild: bool,
    label_widths: HashMap<(String, u8), f32>,
    label_widths_dp: f32,

    // Layout & interaction state
    map_rect: Rect,
    chat_rect: Rect,
    hits: Vec<HitBox>,
    dragging_map: bool,
    dragging_chat: bool,
    drag_moved: bool,
    pointer_down_pos: (f32, f32),
    last_pointer: (f32, f32),
}

impl JakApp {
    pub fn new(
        gl: &Gl,
        db_path: PathBuf,
        pmtiles_path: PathBuf,
        model_path: Option<PathBuf>,
        llama_url: Option<String>,
        theme: MapTheme,
    ) -> Result<Self, String> {
        let map_engine = Arc::new(MapEngine::open(&pmtiles_path)?);
        let street_router = map_engine.street_router();
        let router = TransitRouter::open(&db_path)?.with_street_router(street_router.clone());

        // 1. Spawn 2 background PMTiles tile worker threads (zero UI stalls!)
        let tile_queue = Arc::new((
            Mutex::new(TileQueue {
                stack: Vec::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let (tile_tx, tile_rx) = mpsc::channel::<(TileKey, RasterTile)>();
        for idx in 0..2 {
            let eng = Arc::clone(&map_engine);
            let tq = Arc::clone(&tile_queue);
            let tx = tile_tx.clone();
            let _ = std::thread::Builder::new()
                .name(format!("jak-tile-{idx}"))
                .spawn(move || loop {
                    let key = {
                        let (lock, cv) = &*tq;
                        let mut q = lock.lock().unwrap();
                        while q.stack.is_empty() && !q.shutdown {
                            q = cv.wait(q).unwrap();
                        }
                        if q.shutdown {
                            break;
                        }
                        q.stack.pop()
                    };
                    if let Some(k) = key {
                        let rt = eng.rasterize_tile(k, tile_px_for_zoom(k.z));
                        if tx.send((k, rt)).is_err() {
                            break;
                        }
                    }
                });
        }

        // 1b. Spawn 1-slot latest-wins background Navigation Mode vector rasterizer (keeps pinch/zoom at locked 60-120 FPS!)
        let nav_queue = Arc::new((
            Mutex::new(NavWorkerQueue {
                pending: None,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let (nav_tx, nav_rx) = mpsc::channel::<NavResult>();
        {
            let eng = Arc::clone(&map_engine);
            let nq = Arc::clone(&nav_queue);
            let _ = std::thread::Builder::new()
                .name("jak-nav-worker".to_string())
                .spawn(move || loop {
                    let job = {
                        let (lock, cv) = &*nq;
                        let mut q = lock.lock().unwrap();
                        while q.pending.is_none() && !q.shutdown {
                            q = cv.wait(q).unwrap();
                        }
                        if q.shutdown {
                            break;
                        }
                        q.pending.take()
                    };
                    if let Some(j) = job {
                        let params = NavFrameParams {
                            width: j.width,
                            height: j.height,
                            res_scale: j.res_scale,
                            ui_scale: j.ui_scale,
                            fast_mode: j.fast_mode,
                            center_lon: j.center_lon,
                            center_lat: j.center_lat,
                            zoom: j.zoom,
                            anchor_x_frac: j.anchor_x_frac,
                            anchor_y_frac: j.anchor_y_frac,
                            map_rotation_deg: j.map_rotation_deg,
                            user_coord: j.user_coord,
                            user_heading_deg: j.user_heading_deg,
                            theme: j.theme,
                            route_opt: j.route_opt.as_ref(),
                            walk_poly: j.walk_poly.as_deref(),
                        };
                        let rgba = eng.rasterize_nav_frame(&params);
                        let res = NavResult {
                            seq: j.seq,
                            width: j.width,
                            height: j.height,
                            center_lon: j.center_lon,
                            center_lat: j.center_lat,
                            zoom: j.zoom,
                            map_rotation_deg: j.map_rotation_deg,
                            fast_mode: j.fast_mode,
                            rgba,
                        };
                        if nav_tx.send(res).is_err() {
                            break;
                        }
                    }
                });
        }

        // 2. Spawn dedicated background AI worker (NEVER blocks on heavy CoreML/GGUF load!)
        //    plus a separate low-QoS `jak-ai-loader` thread so queries answer immediately via
        //    pure-Rust rule parser + RAPTOR while ANE / GGUF compiles and warms in the background.
        let has_model_asset = model_path
            .as_ref()
            .is_some_and(|p| p.is_file() || p.join("chunk_a.mlmodelc").exists());
        let init_badge = if has_model_asset && jak_llm::llama_ffi::EmbeddedLlm::compiled_in() {
            "Qwen3.5-0.8B • Loading".to_string()
        } else if llama_url.is_some() {
            "Qwen3.5-0.8B • Local".to_string()
        } else {
            "Local Router".to_string()
        };

        let (ai_tx, ai_req_rx) = mpsc::channel::<AiReq>();
        let (ai_resp_tx, ai_rx) = mpsc::channel::<AiResp>();
        let should_spawn_loader = has_model_asset && jak_llm::llama_ffi::EmbeddedLlm::compiled_in();
        {
            let db_for_ai = db_path.clone();
            let model_for_ai = model_path.clone();
            let url_for_ai = llama_url.clone();
            let street_for_ai = street_router.clone();
            let tx_for_reload = ai_tx.clone();
            let resp_for_ai = ai_resp_tx.clone();
            let _ = std::thread::Builder::new()
                .name("jak-ai-worker".to_string())
                .spawn(move || {
                    let Ok(mut ai_router) = TransitRouter::open(&db_for_ai) else {
                        let _ = resp_for_ai.send(AiResp::EngineStatus("Local Router".to_string()));
                        return;
                    };
                    ai_router.set_street_router(Some(street_for_ai.clone()));
                    let mut assistant = LocalAssistant::with_model(model_for_ai.clone(), url_for_ai);
                    assistant.set_allow_lazy_load(false);
                    if should_spawn_loader {
                        assistant.set_model_loading(true);
                    }
                    let _ = resp_for_ai.send(AiResp::EngineStatus(assistant.engine_badge()));

                    while let Ok(req) = ai_req_rx.recv() {
                        match req {
                            AiReq::ReloadDb(new_db) => {
                                if let Ok(mut r) = TransitRouter::open(&new_db) {
                                    r.set_street_router(Some(street_for_ai.clone()));
                                    ai_router = r;
                                }
                            }
                            AiReq::LoadModel(new_model) => {
                                assistant.set_model_loading(true);
                                spawn_ai_loader(new_model, tx_for_reload.clone(), resp_for_ai.clone());
                            }
                            AiReq::AttachModel { path, llm } => {
                                assistant.attach_embedded(path, llm);
                                let _ = resp_for_ai.send(AiResp::EngineStatus(assistant.engine_badge()));
                            }
                            AiReq::ModelLoadFailed => {
                                assistant.mark_model_load_failed();
                                let _ = resp_for_ai.send(AiResp::EngineStatus(assistant.engine_badge()));
                            }
                            AiReq::ReloadLora { base_path, lora_path, medusa_path } => {
                                let _ = resp_for_ai.send(AiResp::EngineStatus("Qwen3.5-0.8B • Updating…".to_string()));
                                assistant.reload_lora(&base_path, &lora_path, medusa_path.as_deref());
                                let _ = resp_for_ai.send(AiResp::EngineStatus(assistant.engine_badge()));
                            }
                            AiReq::SetGpsOrigin(stop_name) => {
                                assistant.set_gps_origin(stop_name);
                            }
                            AiReq::RestoreRoute(r) => {
                                if r.status == "ok" && !r.options.is_empty() {
                                    let restored_orig = if r.origin.starts_with("My Location") {
                                        assistant.gps_origin.clone().unwrap_or_else(|| r.origin.clone())
                                    } else {
                                        r.origin.clone()
                                    };
                                    assistant.base_origin = Some(restored_orig.clone());
                                    assistant.base_destination = Some(r.destination.clone());
                                    assistant.last_origin = Some(restored_orig);
                                    assistant.last_destination = Some(r.destination.clone());
                                    assistant.base_waypoints = if r.waypoints.len() >= 3 {
                                        let mut wps = r.waypoints.clone();
                                        if wps[0].starts_with("My Location") {
                                            if let Some(go) = &assistant.gps_origin {
                                                wps[0] = go.clone();
                                            }
                                        }
                                        Some(wps)
                                    } else {
                                        None
                                    };
                                }
                            }
                            AiReq::ClearChat => {
                                assistant.reset_conversation();
                            }
                            AiReq::SyncFilters(f) => {
                                assistant.sync_filters(f);
                            }
                            AiReq::ApplyFilters { seq, filters, label } => {
                                let fallback_f = filters.clone();
                                let turn = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    assistant.apply_filters(&ai_router, filters, &label)
                                }))
                                .unwrap_or_else(|_| AssistantTurn {
                                    user: label,
                                    reply: "Could not apply filter — please retry.".to_string(),
                                    route: None,
                                    engine: "Local Router".to_string(),
                                    llm_ms: 0.0,
                                    filters: fallback_f,
                                });
                                if resp_for_ai.send(AiResp::Turn { seq, turn }).is_err() {
                                    break;
                                }
                            }
                            AiReq::Query { seq, text: q } => {
                                let turn = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    assistant.ask(&ai_router, &q)
                                }))
                                .unwrap_or_else(|_| {
                                    let mut fb = LocalAssistant::new(None);
                                    fb.gps_origin = assistant.gps_origin.clone();
                                    fb.filters = assistant.filters.clone();
                                    fb.ask(&ai_router, &q)
                                });
                                if resp_for_ai.send(AiResp::Turn { seq, turn }).is_err() {
                                    break;
                                }
                            }
                        }
                    }
                });
        }
        if should_spawn_loader {
            if let Some(mp) = model_path.clone() {
                spawn_ai_loader(mp, ai_tx.clone(), ai_resp_tx.clone());
            }
        }

        // Pre-warm central Jakarta z=11 tiles so initial map & zoom-out never flash blank
        let mut tile_cache = HashMap::new();
        let mut tile_lru = VecDeque::new();
        for tx in 1631..=1632u32 {
            let k = TileKey { z: 11, x: tx, y: 1058, theme };
            let rt = map_engine.rasterize_tile(k, tile_px_for_zoom(11));
            let gpu_tile = gpu::page_tile(gl, rt.width, rt.height, &rt.rgba);
            tile_cache.insert(k, CachedTile { gpu_tile, labels: rt.labels });
            tile_lru.push_back(k);
        }

        let welcome = Self::welcome_message();
        let (db_tx, db_rx) = mpsc::channel::<DbUpdateEvent>();
        let (model_tx, model_rx) = mpsc::channel::<ModelDownloadEvent>();
        let mut init_prefs = DbUpdatePrefs::default();
        if !router.built_at.is_empty() {
            init_prefs.installed_built_at = router.built_at.clone();
        }

        Ok(Self {
            router,
            map_engine,
            theme,
            center_lon: 106.827,
            center_lat: -6.195,
            zoom: 12.2,
            target_zoom: 12.2,
            last_camera_move: Instant::now() - Duration::from_secs(1),
            gps_coord: None,
            gps_nearest_label: None,
            gps_live: false,
            heading_deg: None,
            storage_dir: None,
            db_path,
            db_prefs: init_prefs,
            db_modal_open: false,
            db_checking: false,
            db_status_msg: "Ready (local DB)".to_string(),
            db_last_auto_poll: Instant::now(),
            db_tx,
            db_rx,
            model_download_dir: None,
            model_downloading: false,
            model_dl_bytes: 0,
            model_dl_total: 0,
            model_dl_status: if has_model_asset { "Installed".to_string() } else { "Not installed (505 MB)".to_string() },
            model_dl_cancel: Arc::new(AtomicBool::new(false)),
            model_tx,
            model_rx,
            saved_trip: None,
            speech_queue: VecDeque::new(),
            nav_mode: false,
            nav_heading_up: true,
            nav_follow_user: true,
            nav_smooth_heading: None,
            nav_tile: None,
            nav_last_sig: None,
            nav_anchor: None,
            nav_last_raster: Instant::now() - Duration::from_secs(1),
            nav_fast_rendered: false,
            nav_dispatched_gen: 0,
            nav_completed_gen: 0,
            nav_dirty: true,
            nav_queue,
            nav_rx,
            last_dp: 1.0,
            safe_top: 0.0,
            safe_bottom: 0.0,
            keyboard_inset: 0.0,
            native_composer: false,
            input_text: String::new(),
            input_focused: false,
            prompt_requested: false,
            ai_badge: init_badge,
            ai_thinking: false,
            ai_query_seq: 0,
            ai_pending_seq: None,
            ai_thinking_since: None,
            ai_last_query_text: String::new(),
            ai_last_gps_token: None,
            filters: RouteFilters::default(),
            chat: vec![welcome],
            current_route: None,
            selected_opt: 0,
            chat_scroll_y: 0.0,
            chat_max_scroll: 0.0,
            chat_auto_bottom: true,
            ai_tx,
            ai_rx,
            tile_queue,
            tile_rx,
            tiles_in_flight: HashSet::new(),
            page_draw: PageDraw::new(gl),
            tile_cache,
            tile_lru,
            overlay_tile: None,
            overlay_anchor: None,
            overlay_force_rebuild: true,
            label_widths: HashMap::new(),
            label_widths_dp: 0.0,
            map_rect: Rect::default(),
            chat_rect: Rect::default(),
            hits: Vec::new(),
            dragging_map: false,
            dragging_chat: false,
            drag_moved: false,
            pointer_down_pos: (0.0, 0.0),
            last_pointer: (0.0, 0.0),
        })
    }

    fn apply_turn(&mut self, turn: AssistantTurn) {
        self.ai_thinking = false;
        self.ai_pending_seq = None;
        self.ai_thinking_since = None;
        self.filters = turn.filters;
        let meta = match (&turn.route, turn.llm_ms > 0.5) {
            (Some(r), true) => format!("{} {:.0} ms • RAPTOR {:.1} ms • {} WIB", turn.engine, turn.llm_ms, r.elapsed_ms, r.query_time),
            (Some(r), false) => format!("RAPTOR {:.1} ms • {} WIB", r.elapsed_ms, r.query_time),
            (None, true) => format!("{} {:.0} ms", turn.engine, turn.llm_ms),
            (None, false) => String::new(),
        };
        if let Some(res) = turn.route.clone() {
            if res.status == "ok" && !res.options.is_empty() {
                self.selected_opt = 0;
                self.current_route = Some(res);
                self.fit_current_route();
                self.overlay_force_rebuild = true;
            }
        }
        self.chat.push(ChatMsg {
            is_user: false,
            text: turn.reply,
            meta,
            route: turn.route,
        });
        if self.chat.len() > 24 {
            self.chat.drain(0..(self.chat.len() - 24));
        }
        self.chat_auto_bottom = true;
        self.persist_chat_history();
    }

    /// Watchdog: if the AI worker ever stalls >12 s (e.g. CoreML ANE `aned` suspension),
    /// answer immediately with the pure-Rust rule parser + RAPTOR so UI never hangs forever.
    fn check_ai_watchdog(&mut self) -> bool {
        if !self.ai_thinking {
            return false;
        }
        let timed_out = self
            .ai_thinking_since
            .is_some_and(|t| t.elapsed() >= Duration::from_secs(12));
        if !timed_out {
            return false;
        }
        let q = self.ai_last_query_text.clone();
        let mut fb = LocalAssistant::new(None);
        fb.gps_origin = self.ai_last_gps_token.clone();
        fb.filters = self.filters.clone();
        if let Some(r) = &self.current_route {
            if r.status == "ok" && !r.options.is_empty() {
                fb.base_origin = Some(r.origin.clone());
                fb.base_destination = Some(r.destination.clone());
                fb.last_origin = Some(r.origin.clone());
                fb.last_destination = Some(r.destination.clone());
            }
        }
        let mut turn = fb.ask(&self.router, &q);
        turn.engine = "Local Router (timeout fallback)".to_string();
        self.apply_turn(turn);
        true
    }

    /// Async query dispatch: appends user bubble immediately and runs Qwen3.5-0.8B off-thread.
    pub fn run_query(&mut self, q: &str) {
        let trimmed = q.trim();
        if trimmed.is_empty() {
            return;
        }
        self.chat.push(ChatMsg {
            is_user: true,
            text: trimmed.to_string(),
            meta: String::new(),
            route: None,
        });
        self.ai_query_seq = self.ai_query_seq.wrapping_add(1);
        let seq = self.ai_query_seq;
        self.ai_pending_seq = Some(seq);
        self.ai_thinking_since = Some(Instant::now());
        self.ai_last_query_text = trimmed.to_string();
        self.chat_auto_bottom = true;
        self.ai_thinking = true;
        let _ = self.ai_tx.send(AiReq::Query {
            seq,
            text: trimmed.to_string(),
        });
    }

    /// Trigger stateful filter toggle without spamming duplicate prompt text.
    fn dispatch_filter_toggle(&mut self, next: RouteFilters, label: &str) {
        self.filters = next.clone();
        self.chat.push(ChatMsg {
            is_user: true,
            text: label.to_string(),
            meta: String::new(),
            route: None,
        });
        self.ai_query_seq = self.ai_query_seq.wrapping_add(1);
        let seq = self.ai_query_seq;
        self.ai_pending_seq = Some(seq);
        self.ai_thinking_since = Some(Instant::now());
        self.ai_last_query_text = label.to_string();
        self.chat_auto_bottom = true;
        self.ai_thinking = true;
        let _ = self.ai_tx.send(AiReq::ApplyFilters {
            seq,
            filters: next,
            label: label.to_string(),
        });
    }

    /// Synchronous query (for headless `--shot` CLI captures and automated tests).
    pub fn run_query_sync(&mut self, q: &str) {
        self.run_query(q);
        let want_seq = self.ai_pending_seq;
        let deadline = Instant::now() + Duration::from_secs(30);
        while self.ai_thinking && Instant::now() < deadline {
            match self.ai_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(AiResp::EngineStatus(s)) => self.ai_badge = s,
                Ok(AiResp::Turn { seq, turn }) => {
                    if want_seq == Some(seq) {
                        self.apply_turn(turn);
                        break;
                    }
                }
                Err(_) => {}
            }
        }
    }

    pub fn poll_async(&mut self, gl: &Gl) -> bool {
        let mut changed = false;

        while let Ok(resp) = self.ai_rx.try_recv() {
            match resp {
                AiResp::EngineStatus(s) => {
                    self.ai_badge = s;
                    changed = true;
                }
                AiResp::Turn { seq, turn } => {
                    if self.ai_pending_seq == Some(seq) {
                        self.apply_turn(turn);
                        changed = true;
                    }
                }
            }
        }
        if self.check_ai_watchdog() {
            changed = true;
        }

        for _ in 0..8 {
            let Ok((key, rt)) = self.tile_rx.try_recv() else {
                break;
            };
            self.tiles_in_flight.remove(&key);
            if !self.tile_cache.contains_key(&key) {
                if self.tile_cache.len() >= MAX_CACHED_TILES {
                    if let Some(old_k) = self.tile_lru.pop_front() {
                        if let Some(old) = self.tile_cache.remove(&old_k) {
                            gpu::delete_tile(gl, old.gpu_tile);
                        }
                    }
                }
                let gpu_tile = gpu::page_tile(gl, rt.width, rt.height, &rt.rgba);
                self.tile_cache.insert(key, CachedTile { gpu_tile, labels: rt.labels });
                self.tile_lru.push_back(key);
                changed = true;
            }
        }

        // Upload latest completed background Navigation Mode vector frame (zero UI-thread raster stalls!)
        let mut latest_nav: Option<NavResult> = None;
        while let Ok(res) = self.nav_rx.try_recv() {
            latest_nav = Some(res);
        }
        if let Some(res) = latest_nav {
            let need_alloc = match &self.nav_tile {
                Some((tw, th, _)) => *tw != res.width || *th != res.height,
                None => true,
            };
            if need_alloc {
                if let Some((_, _, old)) = self.nav_tile.take() {
                    gpu::delete_tile(gl, old);
                }
                let ft = gpu::frame_tile(gl, res.width, res.height);
                self.nav_tile = Some((res.width, res.height, ft));
            }
            if let Some((_, _, tile)) = &self.nav_tile {
                gpu::write_frame(gl, tile, res.width, res.height, &res.rgba);
            }
            self.nav_anchor = Some((res.center_lon, res.center_lat, res.zoom, res.map_rotation_deg));
            self.nav_last_raster = Instant::now();
            self.nav_fast_rendered = res.fast_mode;
            self.nav_completed_gen = self.nav_completed_gen.max(res.seq);
            changed = true;
        }

        if self.drain_db_events() {
            changed = true;
        }
        if self.drain_model_events() {
            changed = true;
        }
        if !self.db_checking
            && self.storage_dir.is_some()
            && self.db_last_auto_poll.elapsed() >= Duration::from_secs(60)
        {
            self.db_last_auto_poll = Instant::now();
            if is_update_due(&self.db_prefs) {
                self.trigger_db_update(true);
            }
        }

        changed
    }

    pub fn wait_tiles(&mut self, gl: &Gl) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while (!self.tiles_in_flight.is_empty() || self.nav_completed_gen < self.nav_dispatched_gen) && Instant::now() < deadline {
            if self.nav_completed_gen < self.nav_dispatched_gen {
                if let Ok(res) = self.nav_rx.recv_timeout(Duration::from_millis(40)) {
                    let need_alloc = match &self.nav_tile {
                        Some((tw, th, _)) => *tw != res.width || *th != res.height,
                        None => true,
                    };
                    if need_alloc {
                        if let Some((_, _, old)) = self.nav_tile.take() {
                            gpu::delete_tile(gl, old);
                        }
                        let ft = gpu::frame_tile(gl, res.width, res.height);
                        self.nav_tile = Some((res.width, res.height, ft));
                    }
                    if let Some((_, _, tile)) = &self.nav_tile {
                        gpu::write_frame(gl, tile, res.width, res.height, &res.rgba);
                    }
                    self.nav_anchor = Some((res.center_lon, res.center_lat, res.zoom, res.map_rotation_deg));
                    self.nav_fast_rendered = res.fast_mode;
                    self.nav_completed_gen = self.nav_completed_gen.max(res.seq);
                }
            }
            if let Ok((key, rt)) = self.tile_rx.recv_timeout(Duration::from_millis(40)) {
                self.tiles_in_flight.remove(&key);
                if !self.tile_cache.contains_key(&key) {
                    let gpu_tile = gpu::page_tile(gl, rt.width, rt.height, &rt.rgba);
                    self.tile_cache.insert(key, CachedTile { gpu_tile, labels: rt.labels });
                    self.tile_lru.push_back(key);
                }
            }
        }
    }

    pub fn poll_ai_only(&mut self) -> bool {
        let mut changed = false;
        while let Ok(resp) = self.ai_rx.try_recv() {
            match resp {
                AiResp::EngineStatus(s) => {
                    self.ai_badge = s;
                    changed = true;
                }
                AiResp::Turn { seq, turn } => {
                    if self.ai_pending_seq == Some(seq) {
                        self.apply_turn(turn);
                        changed = true;
                    }
                }
            }
        }
        if self.check_ai_watchdog() {
            changed = true;
        }
        if self.drain_db_events() {
            changed = true;
        }
        if self.drain_model_events() {
            changed = true;
        }
        changed
    }

    pub fn set_model_download_dir(&mut self, dir: PathBuf) {
        let modular = has_modular_ai_installed(&dir);
        let any = has_any_ai_installed(&dir);
        let st = load_ai_state(&dir);
        self.model_download_dir = Some(dir);
        if !self.model_downloading {
            self.model_dl_status = if modular {
                let ver = if st.adapter_version.is_empty() { "v4" } else { st.adapter_version.as_str() };
                format!("Modular Base + LoRA {ver} installed")
            } else if any {
                "Legacy model installed (upgrade to Modular)".to_string()
            } else {
                "Not installed (Base + ~19 MB LoRA)".to_string()
            };
        }
    }

    fn start_model_download(&mut self) {
        if self.model_downloading {
            return;
        }
        let Some(dir) = self.model_download_dir.clone() else {
            return;
        };
        let modular = has_modular_ai_installed(&dir);
        self.model_downloading = true;
        self.model_dl_bytes = 0;
        self.model_dl_total = if modular { 20_000_000 } else { updater::MODEL_EXPECTED_BYTES };
        self.model_dl_status = if modular {
            "Checking incremental LoRA update…".to_string()
        } else {
            "Connecting to download AI model…".to_string()
        };
        self.model_dl_cancel = Arc::new(AtomicBool::new(false));
        spawn_model_download(dir, self.model_tx.clone(), self.model_dl_cancel.clone());
    }

    fn cancel_model_download(&mut self) {
        if self.model_downloading {
            self.model_dl_cancel.store(true, Ordering::Relaxed);
            self.model_dl_status = "Cancelling download…".to_string();
        }
    }

    fn drain_model_events(&mut self) -> bool {
        let mut changed = false;
        while let Ok(ev) = self.model_rx.try_recv() {
            changed = true;
            match ev {
                ModelDownloadEvent::Stage(msg) => {
                    self.model_dl_status = msg;
                }
                ModelDownloadEvent::Progress { downloaded, total, stage } => {
                    self.model_dl_bytes = downloaded;
                    self.model_dl_total = total.max(1);
                    let pct = ((downloaded as f64 / self.model_dl_total as f64) * 100.0).clamp(0.0, 100.0);
                    let dl_mb = downloaded as f64 / (1024.0 * 1024.0);
                    let tot_mb = self.model_dl_total as f64 / (1024.0 * 1024.0);
                    self.model_dl_status = format!("{stage}: {pct:.0}% ({dl_mb:.1} / {tot_mb:.1} MB)");
                }
                ModelDownloadEvent::UpToDate { adapter_version } => {
                    self.model_downloading = false;
                    self.model_dl_status = format!("AI up to date (LoRA {adapter_version})");
                }
                ModelDownloadEvent::Finished {
                    base_path,
                    lora_path,
                    medusa_path,
                    adapter_version,
                    incremental,
                } => {
                    self.model_downloading = false;
                    self.model_dl_bytes = self.model_dl_total;
                    if incremental {
                        self.model_dl_status = format!("Updated LoRA {adapter_version}! Hot-swapping…");
                        let _ = self.ai_tx.send(AiReq::ReloadLora {
                            base_path,
                            lora_path,
                            medusa_path,
                        });
                    } else {
                        self.model_dl_status = format!("Downloaded Base + LoRA {adapter_version}! Loading…");
                        self.ai_badge = "Qwen3.5-0.8B • Loading".to_string();
                        let _ = self.ai_tx.send(AiReq::LoadModel(base_path));
                    }
                }
                ModelDownloadEvent::Cancelled => {
                    self.model_downloading = false;
                    self.model_dl_status = "Download cancelled".to_string();
                }
                ModelDownloadEvent::Failed(msg) => {
                    self.model_downloading = false;
                    self.model_dl_status = msg;
                }
            }
        }
        changed
    }

    fn drain_db_events(&mut self) -> bool {
        let mut changed = false;
        while let Ok(ev) = self.db_rx.try_recv() {
            changed = true;
            match ev {
                DbUpdateEvent::Status(msg) => {
                    self.db_status_msg = msg;
                }
                DbUpdateEvent::UpToDate {
                    built_at,
                    checked_epoch,
                    db_sha256,
                    ..
                } => {
                    self.db_checking = false;
                    self.db_prefs.last_check_epoch = checked_epoch;
                    if !db_sha256.is_empty() {
                        self.db_prefs.installed_db_sha256 = db_sha256;
                    }
                    if !built_at.is_empty() {
                        self.db_prefs.installed_built_at = built_at;
                    }
                    self.persist_db_prefs();
                    self.db_status_msg = "Database is up to date".to_string();
                }
                DbUpdateEvent::Updated {
                    db_path,
                    built_at,
                    stops,
                    routes,
                    checked_epoch,
                    db_sha256,
                } => {
                    self.db_checking = false;
                    if let Ok(mut new_router) = TransitRouter::open(&db_path) {
                        new_router.set_street_router(Some(self.map_engine.street_router()));
                        self.router = new_router;
                        self.db_path = db_path.clone();
                        let _ = self.ai_tx.send(AiReq::ReloadDb(db_path));
                        self.db_prefs.last_check_epoch = checked_epoch;
                        self.db_prefs.installed_db_sha256 = db_sha256;
                        self.db_prefs.installed_built_at = built_at;
                        self.persist_db_prefs();
                        let (sc, rc) = self.router.stats();
                        let s_show = if stops > 0 { stops } else { sc };
                        let r_show = if routes > 0 { routes } else { rc };
                        self.db_status_msg = format!("Updated live! ({s_show} stops • {r_show} routes)");
                    } else {
                        self.db_status_msg = "Reload failed — kept previous DB".to_string();
                    }
                }
                DbUpdateEvent::Failed { message, silent } => {
                    self.db_checking = false;
                    if !silent || self.db_modal_open {
                        self.db_status_msg = message;
                    } else {
                        self.db_status_msg = "Offline — using local DB".to_string();
                    }
                }
            }
        }
        changed
    }

    pub fn is_ai_busy(&self) -> bool {
        self.ai_thinking || self.ai_badge.contains("Loading") || self.db_checking || self.model_downloading
    }

    pub fn needs_fast_redraw(&self) -> bool {
        let zoom_animating = (self.target_zoom - self.zoom).abs() > 0.002;
        if self.is_nav_mode() {
            let hdg_animating = self.nav_smooth_heading.is_some_and(|cur| {
                let raw = self.effective_nav_raw_heading();
                let diff = (raw - cur + 540.0).rem_euclid(360.0) - 180.0;
                diff.abs() > 0.6
            });
            let anchor_stale = self.nav_anchor.is_some_and(|(alon, alat, az, arot)| {
                (alon - self.center_lon).abs() > 1e-6
                    || (alat - self.center_lat).abs() > 1e-6
                    || (az - self.zoom).abs() > 0.01
                    || (arot - self.current_nav_rotation_deg()).abs() > 0.5
            });
            let nav_busy = self.nav_completed_gen < self.nav_dispatched_gen;
            return zoom_animating || hdg_animating || self.nav_dirty || self.nav_fast_rendered || nav_busy || anchor_stale;
        }
        let tiles_busy = !self.tiles_in_flight.is_empty();
        let overlay_pending = self.overlay_force_rebuild || self.overlay_needs_settled_refresh();
        zoom_animating || tiles_busy || overlay_pending
    }

    pub fn needs_redraw(&self) -> bool {
        self.needs_fast_redraw() || self.ai_thinking
    }

    fn overlay_needs_settled_refresh(&self) -> bool {
        let Some(anc) = self.overlay_anchor else {
            return true;
        };
        (anc.center_lon - self.center_lon).abs() > 1e-6
            || (anc.center_lat - self.center_lat).abs() > 1e-6
            || (anc.zoom - self.zoom).abs() > 0.01
            || anc.theme != self.theme
            || (anc.map_w - self.map_rect.w).abs() > 1.0
            || (anc.map_h - self.map_rect.h).abs() > 1.0
    }

    pub fn fit_current_route(&mut self) {
        let Some(res) = &self.current_route else {
            if let Some([lon, lat]) = self.gps_coord {
                self.center_lon = lon;
                self.center_lat = lat;
                self.zoom = 14.5;
                self.target_zoom = 14.5;
            } else {
                self.center_lon = 106.827;
                self.center_lat = -6.195;
                self.zoom = 12.2;
                self.target_zoom = 12.2;
            }
            self.overlay_force_rebuild = true;
            return;
        };
        let Some(opt) = res.options.get(self.selected_opt) else { return };
        let mut min_lon = res.origin_coord[0].min(res.destination_coord[0]);
        let mut max_lon = res.origin_coord[0].max(res.destination_coord[0]);
        let mut min_lat = res.origin_coord[1].min(res.destination_coord[1]);
        let mut max_lat = res.origin_coord[1].max(res.destination_coord[1]);
        if let Some(ws) = &opt.walk_start {
            for pt in &ws.polyline {
                min_lon = min_lon.min(pt[0]);
                max_lon = max_lon.max(pt[0]);
                min_lat = min_lat.min(pt[1]);
                max_lat = max_lat.max(pt[1]);
            }
        }
        if let Some(we) = &opt.walk_end {
            for pt in &we.polyline {
                min_lon = min_lon.min(pt[0]);
                max_lon = max_lon.max(pt[0]);
                min_lat = min_lat.min(pt[1]);
                max_lat = max_lat.max(pt[1]);
            }
        }
        for leg in &opt.legs {
            for pt in &leg.coords {
                min_lon = min_lon.min(pt[0]);
                max_lon = max_lon.max(pt[0]);
                min_lat = min_lat.min(pt[1]);
                max_lat = max_lat.max(pt[1]);
            }
        }
        self.center_lon = (min_lon + max_lon) * 0.5;
        self.center_lat = (min_lat + max_lat) * 0.5;
        let span_lon = (max_lon - min_lon).max(0.008);
        let span_lat = (max_lat - min_lat).max(0.008);
        let vw = if self.map_rect.w > 100.0 { self.map_rect.w as f64 } else { 780.0 } * 0.72;
        let vh = if self.map_rect.h > 100.0 { self.map_rect.h as f64 } else { 520.0 } * 0.66;
        let zx = (vw * 360.0 / (256.0 * span_lon)).log2();
        let zy = (vh * 180.0 / (256.0 * span_lat)).log2();
        let z = zx.min(zy).clamp(MIN_ZOOM, 15.8);
        self.zoom = z;
        self.target_zoom = z;
        self.overlay_force_rebuild = true;
    }

    pub fn set_safe_insets(&mut self, top_px: f32, bottom_px: f32) {
        self.safe_top = top_px.max(0.0);
        self.safe_bottom = bottom_px.max(0.0);
    }

    pub fn set_native_composer(&mut self, enabled: bool) {
        self.native_composer = enabled;
    }

    pub fn set_keyboard_inset(&mut self, inset_px: f32) {
        let next = inset_px.max(0.0);
        if (self.keyboard_inset - next).abs() > 0.5 {
            self.keyboard_inset = next;
            if next > 1.0 {
                self.chat_auto_bottom = true;
            }
        }
    }

    fn welcome_message() -> ChatMsg {
        ChatMsg {
            is_user: false,
            text: "Halo! Mau ke mana hari ini? (TransJakarta, MRT, LRT, KRL)\nContoh: \"dari Halte Layur ke PIK 2\" atau \"from Blok M to Manggarai\"".to_string(),
            meta: String::new(),
            route: None,
        }
    }

    pub fn clear_chat(&mut self) {
        if self.ai_thinking {
            return;
        }
        self.chat = vec![Self::welcome_message()];
        if let Some(saved) = &self.saved_trip {
            self.current_route = Some(saved.state.route.clone());
            self.selected_opt = saved.state.selected_opt;
        } else {
            self.current_route = None;
            self.selected_opt = 0;
        }
        self.filters = RouteFilters::default();
        self.chat_scroll_y = 0.0;
        self.chat_max_scroll = 0.0;
        self.chat_auto_bottom = true;
        self.fit_current_route();
        self.overlay_force_rebuild = true;
        self.persist_chat_history();
        let _ = self.ai_tx.send(AiReq::ClearChat);
    }

    /// Set writable app storage directory and automatically restore persisted chat history & saved trip!
    pub fn set_storage_dir(&mut self, dir: PathBuf) {
        let _ = std::fs::create_dir_all(&dir);
        self.storage_dir = Some(dir.clone());

        // 1. Restore saved chat history if we haven't added messages yet
        if self.chat.len() <= 1 {
            let hist_path = dir.join("chat_history.json");
            if let Ok(raw) = std::fs::read_to_string(&hist_path) {
                if let Ok(mut msgs) = serde_json::from_str::<Vec<ChatMsg>>(&raw) {
                    if !msgs.is_empty() {
                        if !msgs[0].is_user
                            && msgs[0].route.is_none()
                            && (msgs[0].meta.contains("Offline")
                                || msgs[0].text.contains("100% offline"))
                        {
                            msgs[0] = Self::welcome_message();
                        }
                        self.chat = msgs;
                        if let Some(last_r) = self.chat.iter().rev().find_map(|m| m.route.clone()) {
                            if last_r.status == "ok" && !last_r.options.is_empty() {
                                let _ = self.ai_tx.send(AiReq::RestoreRoute(last_r.clone()));
                                self.current_route = Some(last_r);
                                self.selected_opt = 0;
                                self.fit_current_route();
                            }
                        }
                        self.chat_auto_bottom = true;
                        self.overlay_force_rebuild = true;
                    }
                }
            }
        }

        // 2. Restore persisted Saved Trip Guidance (survives app restarts!)
        if let Some(state) = load_trip_state(&dir) {
            let fallback = state.route.origin_coord;
            if let Some(guide) = SavedTripGuidance::from_saved(self.map_engine.archive(), state, self.gps_coord, fallback) {
                let _ = self.ai_tx.send(AiReq::RestoreRoute(guide.state.route.clone()));
                self.current_route = Some(guide.state.route.clone());
                self.selected_opt = guide.state.selected_opt;
                self.saved_trip = Some(guide);
                self.fit_current_route();
                self.overlay_force_rebuild = true;
            }
        }

        // 3. Load OTA DB update preferences & hot-load any previously downloaded OTA DB
        self.db_prefs = load_prefs(&dir);
        let ota_db = dir.join("tj_offline.db");
        if ota_db != self.db_path && ota_db.is_file() {
            if let Ok(mut r) = TransitRouter::open(&ota_db) {
                // Only prefer previously downloaded OTA DB if it doesn't downgrade a newer bundled POI gazetteer
                if r.gazetteer_count >= self.router.gazetteer_count {
                    r.set_street_router(Some(self.map_engine.street_router()));
                    self.router = r;
                    self.db_path = ota_db.clone();
                    let _ = self.ai_tx.send(AiReq::ReloadDb(ota_db));
                }
            }
        }
        if self.db_prefs.installed_built_at.is_empty() && !self.router.built_at.is_empty() {
            self.db_prefs.installed_built_at = self.router.built_at.clone();
        }
        self.db_last_auto_poll = Instant::now();
        if is_update_due(&self.db_prefs) {
            self.trigger_db_update(true);
        }
    }

    fn persist_db_prefs(&self) {
        if let Some(dir) = &self.storage_dir {
            save_prefs(dir, &self.db_prefs);
        }
    }

    pub fn open_db_modal(&mut self) {
        self.db_modal_open = true;
    }

    pub fn db_status(&self) -> &str {
        &self.db_status_msg
    }

    pub fn trigger_db_update(&mut self, silent: bool) {
        if self.db_checking {
            return;
        }
        let target_db = self
            .storage_dir
            .as_ref()
            .map(|d| d.join("tj_offline.db"))
            .unwrap_or_else(|| self.db_path.clone());
        self.db_checking = true;
        self.db_status_msg = "Checking for updates…".to_string();
        spawn_db_update_check(
            self.db_path.clone(),
            target_db,
            self.db_prefs.installed_db_sha256.clone(),
            silent,
            self.db_tx.clone(),
        );
    }

    pub fn wait_db_update(&mut self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        while self.db_checking && Instant::now() < deadline {
            self.drain_db_events();
            std::thread::sleep(Duration::from_millis(40));
        }
    }

    fn persist_chat_history(&self) {
        let Some(dir) = &self.storage_dir else { return };
        let tmp = dir.join("chat_history.json.tmp");
        let dst = dir.join("chat_history.json");
        if let Ok(json) = serde_json::to_string(&self.chat) {
            if std::fs::write(&tmp, json).is_ok() {
                let _ = std::fs::rename(&tmp, &dst);
            }
        }
    }

    fn persist_saved_trip(&self) {
        let Some(dir) = &self.storage_dir else { return };
        if let Some(g) = &self.saved_trip {
            save_trip_state(dir, &g.state);
        }
    }

    pub fn set_heading(&mut self, deg: f32) {
        if deg.is_finite() {
            self.heading_deg = Some(deg.rem_euclid(360.0));
            if self.is_nav_mode() {
                self.nav_dirty = true;
            }
        }
    }

    pub fn take_speech(&mut self) -> Vec<(String, bool)> {
        self.speech_queue.drain(..).collect()
    }

    pub fn has_walk_nav(&self) -> bool {
        self.saved_trip.is_some()
    }

    pub fn is_nav_mode(&self) -> bool {
        self.nav_mode && self.saved_trip.is_some()
    }

    pub fn set_nav_heading_up(&mut self, heading_up: bool) {
        self.nav_heading_up = heading_up;
        self.nav_dirty = true;
    }

    pub fn set_zoom(&mut self, z: f64) {
        let zc = z.clamp(MIN_ZOOM, MAX_ZOOM);
        self.zoom = zc;
        self.target_zoom = zc;
        self.nav_dirty = true;
    }

    fn effective_nav_user_coord(&self) -> [f64; 2] {
        if let Some([lon, lat]) = self.gps_coord {
            if lat > -6.8 && lat < -5.8 && lon > 106.3 && lon < 107.4 {
                return [lon, lat];
            }
        }
        if let Some(g) = &self.saved_trip {
            if let Some(poly) = g.walk_polyline() {
                if let Some(&first) = poly.first() {
                    return first;
                }
            }
            return g.state.route.origin_coord;
        }
        [self.center_lon, self.center_lat]
    }

    fn compass_bearing_deg(from: [f64; 2], to: [f64; 2]) -> f32 {
        let lat1 = from[1].to_radians();
        let lat2 = to[1].to_radians();
        let dlon = (to[0] - from[0]).to_radians();
        let y = dlon.sin() * lat2.cos();
        let x = lat1.cos() * lat2.sin() - lat1.sin() * lat2.cos() * dlon.cos();
        let deg = y.atan2(x).to_degrees();
        (deg.rem_euclid(360.0)) as f32
    }

    fn effective_nav_raw_heading(&self) -> f32 {
        if let Some(h) = self.heading_deg {
            return h;
        }
        let u = self.effective_nav_user_coord();
        if let Some(g) = &self.saved_trip {
            if let Some(poly) = g.walk_polyline() {
                if poly.len() >= 2 {
                    // Pick first vertex at least ~12 m ahead of the start for clean street alignment
                    let start = poly[0];
                    for &pt in &poly[1..] {
                        let dlat = (pt[1] - start[1]) * 111_000.0;
                        let dlon = (pt[0] - start[0]) * 110_300.0;
                        if dlat.hypot(dlon) >= 12.0 {
                            return Self::compass_bearing_deg(start, pt);
                        }
                    }
                    return Self::compass_bearing_deg(poly[0], poly[1]);
                }
            }
            if let Some((_, target)) = g.target_pin() {
                return Self::compass_bearing_deg(u, target);
            }
        }
        0.0
    }

    fn current_nav_rotation_deg(&self) -> f64 {
        if !self.nav_heading_up {
            return 0.0;
        }
        let hdg = self.nav_smooth_heading.unwrap_or_else(|| self.effective_nav_raw_heading());
        -(hdg as f64)
    }

    fn nav_default_zoom(&self, is_walk: bool) -> f64 {
        let base = if is_walk { 17.85 } else { 16.3 };
        let dpi_boost = (self.last_dp.max(1.0) as f64).log2();
        (base + dpi_boost).clamp(MIN_ZOOM, MAX_ZOOM)
    }

    pub fn enter_nav_mode(&mut self) {
        if self.saved_trip.is_none() {
            return;
        }
        self.nav_mode = true;
        self.nav_follow_user = true;
        let is_walk = self.saved_trip.as_ref().is_some_and(|g| g.walk_polyline().is_some());
        let u = self.effective_nav_user_coord();
        self.center_lon = u[0];
        self.center_lat = u[1];
        let z = self.nav_default_zoom(is_walk);
        self.zoom = z;
        self.target_zoom = z;
        self.nav_smooth_heading = Some(self.effective_nav_raw_heading());
        self.nav_dirty = true;
    }

    pub fn exit_nav_mode(&mut self) {
        if self.nav_mode {
            self.nav_mode = false;
            self.fit_guidance_focus();
            self.overlay_force_rebuild = true;
        }
    }

    /// Save the currently displayed route & option as persistent active Trip Guidance (with offline voice!)
    /// and immediately enter Full-Screen Google Maps–style Navigation Mode.
    pub fn save_and_guide_current_route(&mut self) {
        let Some(route) = self.current_route.clone() else { return };
        if route.status != "ok" || route.options.is_empty() {
            return;
        }
        let fallback = route.origin_coord;
        if let Some((guide, speech)) = SavedTripGuidance::start(
            self.map_engine.archive(),
            route,
            self.selected_opt,
            self.gps_coord,
            fallback,
            true,
        ) {
            if !speech.is_empty() {
                self.speech_queue.push_back((speech, true));
            }
            self.saved_trip = Some(guide);
            self.persist_saved_trip();
            self.enter_nav_mode();
            self.overlay_force_rebuild = true;
        }
    }

    /// Delete the saved trip from disk and stop voice guidance cleanly when done.
    pub fn delete_saved_trip(&mut self) {
        self.saved_trip = None;
        self.nav_mode = false;
        self.nav_dirty = true;
        if let Some(dir) = &self.storage_dir {
            delete_trip_state(dir);
        }
        self.fit_current_route();
        self.overlay_force_rebuild = true;
    }

    pub fn advance_guidance_step(&mut self, delta: isize) {
        let speech = if let Some(g) = &mut self.saved_trip {
            let fallback = g.state.route.origin_coord;
            g.advance_step(self.map_engine.archive(), delta, self.gps_coord, fallback)
                .map(|s| (s, g.state.lang_id))
        } else {
            None
        };
        if let Some((s, is_id)) = speech {
            self.speech_queue.push_back((s, is_id));
        }
        self.persist_saved_trip();
        if self.is_nav_mode() {
            self.enter_nav_mode();
        } else {
            self.fit_guidance_focus();
        }
        self.overlay_force_rebuild = true;
    }

    fn is_current_route_saved(&self) -> bool {
        let (Some(cur), Some(saved)) = (&self.current_route, &self.saved_trip) else {
            return false;
        };
        cur.origin == saved.state.route.origin
            && cur.destination == saved.state.route.destination
            && cur.waypoints == saved.state.route.waypoints
            && self.selected_opt == saved.state.selected_opt
    }

    pub fn fit_guidance_focus(&mut self) {
        let Some(g) = &self.saved_trip else {
            self.fit_current_route();
            return;
        };
        if let Some(poly) = g.walk_polyline() {
            if !poly.is_empty() {
                let mut min_lon = f64::INFINITY;
                let mut max_lon = f64::NEG_INFINITY;
                let mut min_lat = f64::INFINITY;
                let mut max_lat = f64::NEG_INFINITY;
                for &[lon, lat] in poly {
                    min_lon = min_lon.min(lon);
                    max_lon = max_lon.max(lon);
                    min_lat = min_lat.min(lat);
                    max_lat = max_lat.max(lat);
                }
                self.center_lon = (min_lon + max_lon) * 0.5;
                self.center_lat = (min_lat + max_lat) * 0.5;
                let span_lon = (max_lon - min_lon).max(0.0025);
                let span_lat = (max_lat - min_lat).max(0.0025);
                let vw = if self.map_rect.w > 100.0 { self.map_rect.w as f64 } else { 780.0 } * 0.68;
                let vh = if self.map_rect.h > 100.0 { self.map_rect.h as f64 } else { 520.0 } * 0.52;
                let zx = (vw * 360.0 / (256.0 * span_lon)).log2();
                let zy = (vh * 180.0 / (256.0 * span_lat)).log2();
                let z = zx.min(zy).clamp(MIN_ZOOM, 17.2);
                self.zoom = z;
                self.target_zoom = z;
                self.overlay_force_rebuild = true;
                return;
            }
        }
        self.fit_current_route();
    }

    fn has_active_route(&self) -> bool {
        self.current_route
            .as_ref()
            .is_some_and(|r| r.status == "ok" && !r.options.is_empty())
    }

    pub fn set_gps(&mut self, lat: f64, lon: f64) {
        let first_fix = !self.gps_live;
        self.gps_coord = Some([lon, lat]);
        self.gps_live = true;
        if first_fix && self.current_route.is_none() && (lat > -6.8 && lat < -5.8 && lon > 106.3 && lon < 107.3) {
            self.fit_current_route();
        }
        let near = self.router.nearest_stops_at(lat, lon, 1);
        if let Some(st) = near.first() {
            let tok = format!("@gps:{lat:.6},{lon:.6}|{}", st.name);
            self.gps_nearest_label = Some(format!("{} [{}] ({}m)", st.name, st.stop_type, st.distance_m));
            self.ai_last_gps_token = Some(tok.clone());
            let _ = self.ai_tx.send(AiReq::SetGpsOrigin(tok));
        } else {
            self.gps_nearest_label = Some("GPS Outside Jakarta".to_string());
        }
        if let Some(g) = &mut self.saved_trip {
            let prev_len = g.walk_polyline().map(|p| p.len()).unwrap_or(0);
            if let Some(speech) = g.update_gps(self.map_engine.archive(), lon, lat) {
                self.speech_queue.push_back((speech, g.state.lang_id));
            }
            if g.walk_polyline().map(|p| p.len()).unwrap_or(0) != prev_len {
                self.overlay_force_rebuild = true;
            }
            self.nav_dirty = true;
        }
    }

    pub fn take_prompt_request(&mut self) -> bool {
        let req = self.prompt_requested;
        self.prompt_requested = false;
        req
    }

    pub fn cancel_drag(&mut self) {
        self.dragging_map = false;
        self.dragging_chat = false;
    }

    /// Smooth 1:1 focal-point pinch zoom (deep street-level zoom up to z=18.5!).
    pub fn on_pinch_at(&mut self, scale_factor: f32, fx: f32, fy: f32) -> bool {
        if scale_factor <= 0.01 || (scale_factor - 1.0).abs() < 0.0015 {
            return false;
        }
        self.dragging_map = false;
        self.dragging_chat = false;
        let old_zoom = self.zoom;
        let new_zoom = (old_zoom + (scale_factor as f64).log2()).clamp(MIN_ZOOM, MAX_ZOOM);
        if (new_zoom - old_zoom).abs() < 1e-5 {
            return false;
        }
        if !self.is_nav_mode() && self.map_rect.w > 1.0 && self.map_rect.h > 1.0 {
            let map_cx = self.map_rect.x as f64 + self.map_rect.w as f64 * 0.5;
            let map_cy = self.map_rect.y as f64 + self.map_rect.h as f64 * 0.5;
            let dx = fx as f64 - map_cx;
            let dy = fy as f64 - map_cy;
            let old_wx = lon_to_world_x(self.center_lon, old_zoom) + dx;
            let old_wy = lat_to_world_y(self.center_lat, old_zoom) + dy;
            let scale_ratio = 2.0_f64.powf(new_zoom - old_zoom);
            let new_cx = old_wx * scale_ratio - dx;
            let new_cy = old_wy * scale_ratio - dy;
            let world_size = 256.0 * 2.0_f64.powf(new_zoom);
            self.center_lon = ((new_cx / world_size) * 360.0 - 180.0).clamp(106.48, 107.16);
            let n = std::f64::consts::PI * (1.0 - 2.0 * (new_cy / world_size));
            self.center_lat = n.sinh().atan().to_degrees().clamp(-6.54, -5.94);
        }
        self.zoom = new_zoom;
        self.target_zoom = new_zoom;
        self.last_camera_move = Instant::now();
        true
    }

    pub fn on_pinch(&mut self, scale_factor: f32) -> bool {
        let cx = self.map_rect.x + self.map_rect.w * 0.5;
        let cy = self.map_rect.y + self.map_rect.h * 0.5;
        self.on_pinch_at(scale_factor, cx, cy)
    }

    pub fn theme(&self) -> MapTheme {
        self.theme
    }

    pub fn set_theme(&mut self, theme: MapTheme) {
        if self.theme != theme {
            self.theme = theme;
            self.overlay_force_rebuild = true;
            self.nav_dirty = true;
        }
    }

    pub fn on_pointer_down(&mut self, x: f32, y: f32) -> bool {
        self.last_pointer = (x, y);
        self.pointer_down_pos = (x, y);
        self.drag_moved = false;
        self.dragging_map = false;
        self.dragging_chat = false;

        if self.db_modal_open {
            for hb in self.hits.iter().rev() {
                if hb.rect.contains(x, y) {
                    let act = hb.action.clone();
                    self.handle_action(act);
                    return true;
                }
            }
            self.db_modal_open = false;
            return true;
        }

        if self.chat_rect.contains(x, y) {
            self.dragging_chat = true;
            return true;
        }
        for hb in self.hits.iter().rev() {
            if hb.rect.contains(x, y) {
                let act = hb.action.clone();
                self.handle_action(act);
                return true;
            }
        }
        self.input_focused = false;
        if self.map_rect.contains(x, y) {
            self.dragging_map = true;
            return true;
        }
        false
    }

    pub fn on_pointer_move(&mut self, x: f32, y: f32) -> bool {
        let dx = x - self.last_pointer.0;
        let dy = y - self.last_pointer.1;
        self.last_pointer = (x, y);
        let dist_sq = (x - self.pointer_down_pos.0).powi(2) + (y - self.pointer_down_pos.1).powi(2);
        if dist_sq > 64.0 {
            self.drag_moved = true;
        }
        if self.dragging_chat {
            self.chat_auto_bottom = false;
            self.chat_scroll_y = (self.chat_scroll_y - dy).clamp(0.0, self.chat_max_scroll);
            return true;
        }
        if self.dragging_map {
            let world_size = 256.0 * 2.0_f64.powf(self.zoom);
            let (wdx, wdy) = if self.is_nav_mode() {
                self.nav_follow_user = false;
                let rot = self.current_nav_rotation_deg().to_radians();
                let (sr, cr) = rot.sin_cos();
                (dx as f64 * cr + dy as f64 * sr, -dx as f64 * sr + dy as f64 * cr)
            } else {
                (dx as f64, dy as f64)
            };
            let wx = lon_to_world_x(self.center_lon, self.zoom) - wdx;
            let wy = lat_to_world_y(self.center_lat, self.zoom) - wdy;
            self.center_lon = ((wx / world_size) * 360.0 - 180.0).clamp(106.48, 107.16);
            let n = std::f64::consts::PI * (1.0 - 2.0 * (wy / world_size));
            self.center_lat = n.sinh().atan().to_degrees().clamp(-6.54, -5.94);
            self.last_camera_move = Instant::now();
            return true;
        }
        false
    }

    pub fn on_pointer_up(&mut self) {
        if self.dragging_chat && !self.drag_moved {
            let (x, y) = self.last_pointer;
            for hb in self.hits.iter().rev() {
                if hb.rect.contains(x, y) {
                    let act = hb.action.clone();
                    self.handle_action(act);
                    break;
                }
            }
        }
        self.dragging_map = false;
        self.dragging_chat = false;
    }

    pub fn on_scroll(&mut self, delta_y: f32) -> bool {
        if delta_y.abs() < 0.01 {
            return false;
        }
        if self.chat_rect.contains(self.last_pointer.0, self.last_pointer.1) {
            self.chat_auto_bottom = false;
            self.chat_scroll_y = (self.chat_scroll_y - delta_y * 36.0).clamp(0.0, self.chat_max_scroll);
            return true;
        }
        let step = (delta_y as f64 * 0.35).clamp(-0.85, 0.85);
        self.target_zoom = (self.target_zoom + step).clamp(MIN_ZOOM, MAX_ZOOM);
        self.last_camera_move = Instant::now();
        true
    }

    pub fn on_text_input(&mut self, ch: char) -> bool {
        if !ch.is_control() {
            self.input_focused = true;
            self.input_text.push(ch);
            return true;
        }
        false
    }

    pub fn on_backspace(&mut self) -> bool {
        self.input_text.pop().is_some()
    }

    pub fn on_enter(&mut self) -> bool {
        let q = self.input_text.trim().to_string();
        if !q.is_empty() {
            self.input_text.clear();
            self.run_query(&q);
            return true;
        }
        false
    }

    fn handle_action(&mut self, act: Action) {
        match act {
            Action::ToggleTheme => {
                let next = match self.theme {
                    MapTheme::AmoledBlack => MapTheme::PureWhite,
                    MapTheme::PureWhite => MapTheme::AmoledBlack,
                };
                self.set_theme(next);
            }
            Action::ZoomIn => {
                self.target_zoom = (self.target_zoom + 0.9).clamp(MIN_ZOOM, MAX_ZOOM);
                self.last_camera_move = Instant::now();
            }
            Action::ZoomOut => {
                self.target_zoom = (self.target_zoom - 0.9).clamp(MIN_ZOOM, MAX_ZOOM);
                self.last_camera_move = Instant::now();
            }
            Action::FitRoute => {
                self.fit_current_route();
            }
            Action::SaveAndGuide => {
                self.save_and_guide_current_route();
            }
            Action::EnterNavMode => {
                self.enter_nav_mode();
            }
            Action::ExitNavMode => {
                self.exit_nav_mode();
            }
            Action::ToggleNavHeadingUp => {
                self.nav_heading_up = !self.nav_heading_up;
                self.nav_dirty = true;
            }
            Action::NavRecenter => {
                self.nav_follow_user = true;
                let u = self.effective_nav_user_coord();
                self.center_lon = u[0];
                self.center_lat = u[1];
                let is_walk = self.saved_trip.as_ref().is_some_and(|g| g.walk_polyline().is_some());
                self.target_zoom = self.nav_default_zoom(is_walk);
                self.nav_dirty = true;
                self.last_camera_move = Instant::now();
            }
            Action::GuidePrevStep => {
                self.advance_guidance_step(-1);
            }
            Action::GuideNextStep => {
                self.advance_guidance_step(1);
            }
            Action::ToggleGuideMute => {
                if let Some(g) = &mut self.saved_trip {
                    g.toggle_mute();
                }
                self.persist_saved_trip();
            }
            Action::DeleteSavedTrip => {
                self.delete_saved_trip();
            }
            Action::CenterGps => {
                if let Some([lon, lat]) = self.gps_coord {
                    self.center_lon = lon;
                    self.center_lat = lat;
                    self.target_zoom = 15.6;
                    self.last_camera_move = Instant::now();
                    let near = self.router.nearest_stops_at(lat, lon, 1);
                    if let Some(st) = near.first() {
                        let tok = format!("@gps:{lat:.6},{lon:.6}|{}", st.name);
                        self.ai_last_gps_token = Some(tok.clone());
                        let _ = self.ai_tx.send(AiReq::SetGpsOrigin(tok));
                    }
                }
            }
            Action::ToggleOther => {
                if !self.has_active_route() {
                    return;
                }
                let mut f = self.filters.clone();
                f.alt_step = (f.alt_step + 1) % 4;
                let lbl = if f.alt_step == 0 {
                    "Back to primary route".to_string()
                } else {
                    format!("Other route (Alt #{})", f.alt_step + 1)
                };
                self.dispatch_filter_toggle(f, &lbl);
            }
            Action::ToggleCheaper => {
                let mut f = self.filters.clone();
                f.cheaper = !f.cheaper;
                f.alt_step = 0;
                if self.has_active_route() {
                    let lbl = if f.cheaper { "Cheaper route" } else { "Fastest route (Cheaper off)" };
                    self.dispatch_filter_toggle(f, lbl);
                } else {
                    self.filters = f.clone();
                    let _ = self.ai_tx.send(AiReq::SyncFilters(f));
                }
            }
            Action::ToggleBusOnly => {
                let mut f = self.filters.clone();
                f.bus_only = !f.bus_only;
                f.alt_step = 0;
                if self.has_active_route() {
                    let lbl = if f.bus_only { "Bus only (no KRL/MRT/LRT)" } else { "All modes (Bus + Rail)" };
                    self.dispatch_filter_toggle(f, lbl);
                } else {
                    self.filters = f.clone();
                    let _ = self.ai_tx.send(AiReq::SyncFilters(f));
                }
            }
            Action::ToggleSeatFirst => {
                let mut f = self.filters.clone();
                f.prefer_seat = !f.prefer_seat;
                f.alt_step = 0;
                if self.has_active_route() {
                    let lbl = if f.prefer_seat {
                        "Seat first (transfer closer to route start)"
                    } else {
                        "Fastest transfer (Seat first off)"
                    };
                    self.dispatch_filter_toggle(f, lbl);
                } else {
                    self.filters = f.clone();
                    let _ = self.ai_tx.send(AiReq::SyncFilters(f));
                }
            }
            Action::ToggleReverse => {
                if !self.has_active_route() {
                    return;
                }
                let mut f = self.filters.clone();
                f.reversed = !f.reversed;
                f.alt_step = 0;
                let lbl = if f.reversed { "Going back (reversed)" } else { "Original direction" };
                self.dispatch_filter_toggle(f, lbl);
            }
            Action::ToggleTariffSim => {
                let next_2027 = !self.filters.tariff_mode.is_2027_effective();
                let mut f = self.filters.clone();
                f.tariff_mode = if next_2027 {
                    TariffMode::Tariff2027
                } else {
                    TariffMode::Tariff2026
                };
                self.filters = f.clone();
                // Instant 0 ms re-pricing of all displayed routes & chat history bubbles!
                if let Some(r) = &mut self.current_route {
                    r.apply_tariff_mode(next_2027);
                }
                for msg in &mut self.chat {
                    if let Some(r) = &mut msg.route {
                        r.apply_tariff_mode(next_2027);
                    }
                }
                let _ = self.ai_tx.send(AiReq::SyncFilters(f.clone()));
                // Re-run RAPTOR when Cheaper is active OR when toggling 2027 ON while all displayed
                // options cost >= Rp 10,000 (so intra-city Rp 5,000 alternatives like 1A vs T31 surface immediately!).
                let all_expensive_2027 = next_2027
                    && self
                        .current_route
                        .as_ref()
                        .is_some_and(|r| !r.options.is_empty() && r.options.iter().all(|o| o.est_fare_idr >= 10_000));
                if (f.cheaper || all_expensive_2027) && self.has_active_route() {
                    let lbl = if next_2027 {
                        if f.cheaper { "Simulasi Tarif 2 Jan 2027 (Cheaper)" } else { "Simulasi Tarif 2 Jan 2027" }
                    } else {
                        "Tarif 2026 (Cheaper)"
                    };
                    self.dispatch_filter_toggle(f, lbl);
                }
            }
            Action::SetAccessProfile(profile) => {
                let mut f = self.filters.clone();
                if f.access_profile == profile {
                    return;
                }
                f.access_profile = profile;
                f.alt_step = 0;
                let lbl = match profile {
                    AccessProfile::Walk => "Access: Walking streets",
                    AccessProfile::RideNoToll => "Access: Riding (avoid tolls)",
                    AccessProfile::DriveToll => "Access: Driving (allow tolls)",
                    AccessProfile::Auto => "Access: Auto",
                };
                if self.has_active_route() {
                    self.dispatch_filter_toggle(f, lbl);
                } else {
                    self.filters = f.clone();
                    let _ = self.ai_tx.send(AiReq::SyncFilters(f));
                }
            }
            Action::ClearChat => {
                self.clear_chat();
            }
            Action::SelectOption(i) => {
                self.selected_opt = i;
                self.fit_current_route();
                self.overlay_force_rebuild = true;
            }
            Action::FocusInput => {
                self.input_focused = true;
                self.prompt_requested = true;
            }
            Action::SubmitInput => {
                self.on_enter();
            }
            Action::ToggleDbModal => {
                self.db_modal_open = !self.db_modal_open;
            }
            Action::CloseDbModal => {
                self.db_modal_open = false;
            }
            Action::CheckDbUpdateNow => {
                self.trigger_db_update(false);
            }
            Action::SetDbInterval(hours) => {
                self.db_prefs.interval_hours = hours;
                self.persist_db_prefs();
                if hours > 0 && is_update_due(&self.db_prefs) {
                    self.trigger_db_update(true);
                }
            }
            Action::StartModelDownload => {
                self.db_modal_open = true;
                self.start_model_download();
            }
            Action::CancelModelDownload => {
                self.cancel_model_download();
            }
        }
    }

    fn request_tile_async(&mut self, key: TileKey) {
        if self.tile_cache.contains_key(&key) || !self.tiles_in_flight.insert(key) {
            return;
        }
        let (lock, cv) = &*self.tile_queue;
        let mut q = lock.lock().unwrap();
        if q.stack.len() > 24 {
            let dropped: Vec<TileKey> = q.stack.drain(0..12).collect();
            for dk in dropped {
                self.tiles_in_flight.remove(&dk);
            }
        }
        q.stack.push(key);
        cv.notify_one();
    }

    fn cardinal_8(deg: f32) -> &'static str {
        const DIRS: [&str; 8] = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
        let idx = (((deg.rem_euclid(360.0) + 22.5) / 45.0).floor() as usize) % 8;
        DIRS[idx]
    }

    /// Font-independent geometric vector turn-by-turn arrow icon (works identically on iOS, Android & Linux
    /// even when system fonts omit Unicode turn arrows like ↰/↱/↺).
    fn draw_nav_turn_icon(batch: &mut Batch, gl: &Gl, renderer: &mut Renderer, r: Rect, arrow: &str, dp: f32) {
        let cx = r.x + r.w * 0.5;
        let cy = r.y + r.h * 0.5;
        // r.w is already in physical pixels (e.g. 48*dp), so `s` is already scaled by `dp`!
        let s = (r.w.min(r.h) / 48.0).max(0.45 * dp);
        let w = 3.4 * s;
        let col = Rgba::hex(0xFFFFFF);
        let r_stroke = w * 0.52;
        let seg = |b: &mut Batch, x0: f32, y0: f32, x1: f32, y1: f32| {
            let dx = x1 - x0;
            let dy = y1 - y0;
            let len = dx.hypot(dy);
            let steps = ((len / (r_stroke * 0.45)).ceil() as i32).clamp(1, 32);
            for i in 0..=steps {
                let t = i as f32 / steps as f32;
                b.circle(x0 + dx * t, y0 + dy * t, r_stroke, col);
            }
        };
        let head = |b: &mut Batch, tx: f32, ty: f32, dx: f32, dy: f32| {
            let len = dx.hypot(dy).max(1e-4);
            let ux = dx / len;
            let uy = dy / len;
            let px = -uy;
            let py = ux;
            let al = 8.4 * s;
            let aw = 7.2 * s;
            seg(b, tx, ty, tx - ux * al + px * aw, ty - uy * al + py * aw);
            seg(b, tx, ty, tx - ux * al - px * aw, ty - uy * al - py * aw);
        };
        match arrow {
            "↑" => {
                let y0 = cy + 12.0 * s;
                let y1 = cy - 11.0 * s;
                seg(batch, cx, y0, cx, y1);
                head(batch, cx, y1, 0.0, -1.0);
            }
            "↰" => {
                let sx = cx + 6.5 * s;
                let sy0 = cy + 12.0 * s;
                let sy1 = cy - 4.0 * s;
                let tx = cx - 10.5 * s;
                seg(batch, sx, sy0, sx, sy1);
                seg(batch, sx, sy1, tx, sy1);
                head(batch, tx, sy1, -1.0, 0.0);
            }
            "↱" => {
                let sx = cx - 6.5 * s;
                let sy0 = cy + 12.0 * s;
                let sy1 = cy - 4.0 * s;
                let tx = cx + 10.5 * s;
                seg(batch, sx, sy0, sx, sy1);
                seg(batch, sx, sy1, tx, sy1);
                head(batch, tx, sy1, 1.0, 0.0);
            }
            "↖" => {
                let sx = cx + 4.0 * s;
                let sy0 = cy + 12.0 * s;
                let sy1 = cy + 1.0 * s;
                let tx = cx - 9.0 * s;
                let ty = cy - 11.0 * s;
                seg(batch, sx, sy0, sx, sy1);
                seg(batch, sx, sy1, tx, ty);
                head(batch, tx, ty, tx - sx, ty - sy1);
            }
            "↗" => {
                let sx = cx - 4.0 * s;
                let sy0 = cy + 12.0 * s;
                let sy1 = cy + 1.0 * s;
                let tx = cx + 9.0 * s;
                let ty = cy - 11.0 * s;
                seg(batch, sx, sy0, sx, sy1);
                seg(batch, sx, sy1, tx, ty);
                head(batch, tx, ty, tx - sx, ty - sy1);
            }
            "↺" => {
                let rx = cx + 6.5 * s;
                let lx = cx - 6.5 * s;
                let top = cy - 10.0 * s;
                let bot = cy + 11.0 * s;
                let tip_y = cy + 7.5 * s;
                seg(batch, rx, bot, rx, top);
                seg(batch, rx, top, lx, top);
                seg(batch, lx, top, lx, tip_y);
                head(batch, lx, tip_y, 0.0, 1.0);
            }
            "⇄" => {
                let y1 = cy - 5.0 * s;
                let y2 = cy + 5.0 * s;
                let x0 = cx - 10.0 * s;
                let x1 = cx + 10.0 * s;
                seg(batch, x0, y1, x1, y1);
                head(batch, x1, y1, 1.0, 0.0);
                seg(batch, x1, y2, x0, y2);
                head(batch, x0, y2, -1.0, 0.0);
            }
            "✓" => {
                let p0 = (cx - 10.0 * s, cy + 1.0 * s);
                let p1 = (cx - 2.5 * s, cy + 8.5 * s);
                let p2 = (cx + 11.0 * s, cy - 8.0 * s);
                seg(batch, p0.0, p0.1, p1.0, p1.1);
                seg(batch, p1.0, p1.1, p2.0, p2.1);
            }
            "★" => {
                batch.circle(cx, cy - 2.0 * s, 9.5 * s, col);
                batch.circle(cx, cy - 2.0 * s, 4.2 * s, Rgba::hex(0x065F46));
                seg(batch, cx, cy + 6.5 * s, cx, cy + 12.5 * s);
            }
            _ => {
                let em = 21.0 * s;
                let tw = renderer.measure(arrow, em, r.w - 4.0 * dp, Weight::Bold);
                renderer.text(gl, batch, arrow, r.x + (r.w - tw) * 0.5, r.y + r.h * 0.69, em, r.w - 4.0 * dp, col, Weight::Bold);
            }
        }
    }

    /// Google Maps–style Full-Screen Navigation Mode:
    /// - Close-up street-level vector view (`z=17.9`) with Heading-Up rotation & building footprints
    /// - Glowing Google-blue walking ribbon with directional white chevrons
    /// - Crisp user location puck + translucent facing vision cone anchored in lower third
    /// - Prominent emerald/blue Top Turn Header Card + right-side compass/voice/zoom controls
    /// - Compact Bottom Trip Bar (`ETA • dist`, `<`, `Next`, `Chat`, `Done`)
    fn draw_nav_mode(
        &mut self,
        gl: &Gl,
        renderer: &mut Renderer,
        screen: (u32, u32),
        dp: f32,
        dark: bool,
        pal: &Palette,
    ) {
        let (sw, sh) = (screen.0 as f32, screen.1 as f32);
        let bottom_h = 74.0 * dp + self.safe_bottom;
        let map_rect = Rect::new(0.0, 0.0, sw, (sh - bottom_h).max(160.0 * dp));
        self.map_rect = map_rect;
        self.chat_rect = Rect::default();

        // Smooth heading interpolation toward live compass (or walking path bearing fallback)
        let raw_hdg = self.effective_nav_raw_heading();
        let hdg = match self.nav_smooth_heading {
            Some(cur) => {
                let diff = (raw_hdg - cur + 540.0).rem_euclid(360.0) - 180.0;
                if diff.abs() < 0.35 {
                    raw_hdg
                } else {
                    (cur + diff * 0.28).rem_euclid(360.0)
                }
            }
            None => raw_hdg,
        };
        self.nav_smooth_heading = Some(hdg);

        let user_coord = self.effective_nav_user_coord();
        if self.nav_follow_user {
            self.center_lon = user_coord[0];
            self.center_lat = user_coord[1];
        }

        let map_rot_deg = if self.nav_heading_up { -(hdg as f64) } else { 0.0 };
        let anchor_x = 0.5f64;
        let anchor_y = 0.68f64;

        // 1. Clear framebuffer & render/upload rotated close-up street nav texture.
        // During active pinch/pan/zoom-animation, GPU-scale the cached texture at 120 FPS and
        // throttle fast vector updates (~22 Hz), then snap one crisp full-res frame on settle!
        gpu::clear(gl, (screen.0 as i32, screen.1 as i32));

        let gesture_active = self.dragging_map
            || (self.target_zoom - self.zoom).abs() > 0.015
            || self.last_camera_move.elapsed() < Duration::from_millis(85);
        let base_res = (1.50 / dp as f64).clamp(0.55, 1.0);
        let res_scale = if gesture_active {
            (base_res * 0.62).clamp(0.36, 0.72)
        } else {
            base_res
        };
        let nw = ((map_rect.w as f64 * res_scale).round() as u32).max(1);
        let nh = ((map_rect.h as f64 * res_scale).round() as u32).max(1);

        let step_idx = self.saved_trip.as_ref().map(|g| g.state.current_step).unwrap_or(0);
        let sig = (
            nw,
            nh,
            (self.center_lon * 1_000_000.0).round() as i64,
            (self.center_lat * 1_000_000.0).round() as i64,
            (self.zoom * 100.0).round() as i32,
            (map_rot_deg * 2.0).round() as i32,
            (hdg * 2.0).round() as i32,
            dark,
            gesture_active,
            step_idx,
        );

        let can_gpu_reuse = gesture_active
            && !self.nav_dirty
            && self.nav_tile.is_some()
            && self.nav_last_raster.elapsed() < Duration::from_millis(45)
            && self.nav_anchor.is_some_and(|(_, _, az, arot)| {
                (map_rot_deg - arot).abs() < 0.8 && (self.zoom - az).abs() < 0.55
            });

        let need_raster = self.nav_tile.is_none()
            || self.nav_dirty
            || (!can_gpu_reuse && (self.nav_last_sig != Some(sig) || (!gesture_active && self.nav_fast_rendered)));

        if need_raster {
            if self.nav_tile.is_none() {
                // First nav frame: render synchronously once (~3 ms) so entering Nav Mode never flashes blank
                let ft = gpu::frame_tile(gl, nw, nh);
                self.nav_tile = Some((nw, nh, ft));
                let opt_ref = self
                    .saved_trip
                    .as_ref()
                    .and_then(|g| g.state.route.options.get(g.state.selected_opt));
                let walk_poly = self.saved_trip.as_ref().and_then(|g| g.walk_polyline());
                let params = NavFrameParams {
                    width: nw,
                    height: nh,
                    res_scale,
                    ui_scale: dp,
                    fast_mode: false,
                    center_lon: self.center_lon,
                    center_lat: self.center_lat,
                    zoom: self.zoom,
                    anchor_x_frac: anchor_x,
                    anchor_y_frac: anchor_y,
                    map_rotation_deg: map_rot_deg,
                    user_coord,
                    user_heading_deg: hdg,
                    theme: self.theme,
                    route_opt: opt_ref,
                    walk_poly,
                };
                let rgba = self.map_engine.rasterize_nav_frame(&params);
                if let Some((_, _, tile)) = &self.nav_tile {
                    gpu::write_frame(gl, tile, nw, nh, &rgba);
                }
                self.nav_anchor = Some((self.center_lon, self.center_lat, self.zoom, map_rot_deg));
                self.nav_last_raster = Instant::now();
                self.nav_fast_rendered = false;
            } else {
                // Dispatch to 1-slot latest-wins background worker — ZERO UI-thread stalls during pinch/zoom/pan!
                let opt_clone = self
                    .saved_trip
                    .as_ref()
                    .and_then(|g| g.state.route.options.get(g.state.selected_opt))
                    .cloned();
                let walk_clone = self
                    .saved_trip
                    .as_ref()
                    .and_then(|g| g.walk_polyline())
                    .map(|s| s.to_vec());
                self.nav_dispatched_gen += 1;
                let job = NavJob {
                    seq: self.nav_dispatched_gen,
                    width: nw,
                    height: nh,
                    res_scale,
                    ui_scale: dp,
                    fast_mode: gesture_active,
                    center_lon: self.center_lon,
                    center_lat: self.center_lat,
                    zoom: self.zoom,
                    anchor_x_frac: anchor_x,
                    anchor_y_frac: anchor_y,
                    map_rotation_deg: map_rot_deg,
                    user_coord,
                    user_heading_deg: hdg,
                    theme: self.theme,
                    route_opt: opt_clone,
                    walk_poly: walk_clone,
                };
                let (lock, cv) = &*self.nav_queue;
                if let Ok(mut q) = lock.lock() {
                    q.pending = Some(job);
                    cv.notify_one();
                }
            }
            self.nav_last_sig = Some(sig);
            self.nav_dirty = false;
        }

        if let Some((_, _, tile)) = &self.nav_tile {
            let mut scaled = false;
            let dst = if let Some((alon, alat, az, arot)) = self.nav_anchor {
                if (map_rot_deg - arot).abs() < 0.8 && ((self.zoom - az).abs() > 0.002 || (self.center_lon - alon).abs() > 1e-6 || (self.center_lat - alat).abs() > 1e-6) {
                    scaled = true;
                    let scale_f = 2.0_f64.powf(self.zoom - az);
                    let dst_w = map_rect.w as f64 * scale_f;
                    let dst_h = map_rect.h as f64 * scale_f;
                    let (px, py) = nav_project_point(
                        alon,
                        alat,
                        self.center_lon,
                        self.center_lat,
                        self.zoom,
                        map_rect.w as f64,
                        map_rect.h as f64,
                        anchor_x,
                        anchor_y,
                        map_rot_deg,
                    );
                    Rect::new(
                        (map_rect.x as f64 + px as f64 - dst_w * anchor_x) as f32,
                        (map_rect.y as f64 + py as f64 - dst_h * anchor_y) as f32,
                        dst_w as f32,
                        dst_h as f32,
                    )
                } else {
                    map_rect
                }
            } else {
                map_rect
            };
            if scaled {
                let mut bg_b = Batch::new();
                let nav_bg = if dark { Rgba::hex(0x0A0E16) } else { Rgba::hex(0xF2F4F8) };
                bg_b.rect(map_rect, nav_bg, 0.0);
                renderer.draw_layer(gl, &bg_b, (screen.0 as i32, screen.1 as i32), false);
            }
            self.page_draw.draw(gl, screen, &[(tile, dst)], 1.0);
        }

        // 2. Project active target stop pin & route pins onto the rotated navigation map
        let mut pin_batch = Batch::new();
        let proj = |lon: f64, lat: f64| -> (f32, f32) {
            let (sx, sy) = nav_project_point(
                lon,
                lat,
                self.center_lon,
                self.center_lat,
                self.zoom,
                map_rect.w as f64,
                map_rect.h as f64,
                anchor_x,
                anchor_y,
                map_rot_deg,
            );
            (map_rect.x + sx, map_rect.y + sy)
        };

        let top_safe_clear = self.safe_top + 116.0 * dp;
        if let Some((label, [tlon, tlat])) = self.saved_trip.as_ref().and_then(|g| g.target_pin()) {
            let (px, py) = proj(tlon, tlat);
            if px >= 16.0 * dp && px <= sw - 16.0 * dp && py >= top_safe_clear && py <= map_rect.h - 24.0 * dp {
                let em = 11.8 * dp;
                let tw = renderer.measure(label, em, 190.0 * dp, Weight::Bold);
                let pw = tw + 16.0 * dp;
                let ph = 24.0 * dp;
                let r = Rect::new((px - pw * 0.5).clamp(10.0 * dp, sw - pw - 10.0 * dp), py - ph - 10.0 * dp, pw, ph);
                pin_batch.circle(px, py, 9.0 * dp, Rgba::hex(0xDC2626).with_alpha(0.28));
                pin_batch.circle(px, py, 6.2 * dp, Rgba::hex(0xFFFFFF));
                pin_batch.circle(px, py, 4.0 * dp, Rgba::hex(0xDC2626));
                pin_batch.rect(r, Rgba::hex(0xDC2626), 8.0 * dp);
                pin_batch.outline(r, Rgba::hex(0xFFFFFF).with_alpha(0.95), 8.0 * dp, 1.5 * dp);
                renderer.text(gl, &mut pin_batch, label, r.x + 8.0 * dp, r.y + ph * 0.72, em, 190.0 * dp, Rgba::hex(0xFFFFFF), Weight::Bold);
            }
        }
        renderer.draw_layer(gl, &pin_batch, (screen.0 as i32, screen.1 as i32), false);

        // 3. Google Maps–Style Top Turn Header Card + Floating Controls + Compact Bottom Trip Bar
        let Some(banner) = self.saved_trip.as_ref().map(|g| g.banner(self.gps_coord)) else {
            return;
        };

        let pad = 12.0 * dp;
        let card_w = (sw - pad * 2.0).min(520.0 * dp);
        let card_x = (sw - card_w) * 0.5;
        let card_y = self.safe_top + 10.0 * dp;

        let icon_sz = 48.0 * dp;
        let text_x = card_x + 12.0 * dp + icon_sz + 12.0 * dp;
        let text_w = (card_x + card_w - text_x - 12.0 * dp).max(120.0 * dp);
        let instr_lines = wrap_lines(renderer, &banner.instruction, 12.2 * dp, text_w, Weight::Regular);
        let visible_lines = instr_lines.len().min(2);
        let main_h = (56.0 * dp + (visible_lines.saturating_sub(1)) as f32 * 15.5 * dp).max(68.0 * dp);
        let sub_h = 26.0 * dp;
        let card_h = main_h + sub_h;

        let mut ui_batch = Batch::new();

        // Frosted backdrop capture for floating right controls & re-center pill
        let right_hud = Rect::new(sw - 72.0 * dp, card_y + card_h + 10.0 * dp, 64.0 * dp, 240.0 * dp);
        let recenter_zone = Rect::new(12.0 * dp, map_rect.h - 48.0 * dp, 165.0 * dp, 40.0 * dp);
        renderer.capture_backdrop_over(gl, &mut ui_batch, (screen.0 as i32, screen.1 as i32), &[right_hud, recenter_zone]);

        // 3a. Top Google Maps Turn Header Card (Rich Emerald for Walking, Royal Blue for Transit)
        let (hdr_main_bg, hdr_sub_bg, hdr_border) = if banner.is_walk {
            (Rgba::hex(0x065F46).with_alpha(0.97), Rgba::hex(0x044E3A).with_alpha(0.98), Rgba::hex(0x10B981).with_alpha(0.55))
        } else {
            (Rgba::hex(0x1E3A8A).with_alpha(0.97), Rgba::hex(0x172554).with_alpha(0.98), Rgba::hex(0x60A5FA).with_alpha(0.55))
        };
        let hdr_rect = Rect::new(card_x, card_y, card_w, card_h);
        let hdr_main_r = Rect::new(card_x, card_y, card_w, main_h);
        let hdr_sub_r = Rect::new(card_x, card_y + main_h, card_w, sub_h);
        ui_batch.rect_tb(hdr_main_r, hdr_main_bg, 16.0 * dp, 0.0);
        ui_batch.rect_tb(hdr_sub_r, hdr_sub_bg, 0.0, 16.0 * dp);
        ui_batch.outline(hdr_rect, hdr_border, 16.0 * dp, 1.2 * dp);

        // Giant turn arrow badge on left (font-independent geometric vector icon!)
        let arrow_r = Rect::new(card_x + 12.0 * dp, card_y + (main_h - icon_sz) * 0.5, icon_sz, icon_sz);
        ui_batch.rect(arrow_r, Rgba::hex(0xFFFFFF).with_alpha(0.16), 12.0 * dp);
        Self::draw_nav_turn_icon(&mut ui_batch, gl, renderer, arrow_r, banner.arrow, dp);

        // Bold headline + wrapped instruction
        renderer.text(gl, &mut ui_batch, &banner.headline, text_x, card_y + 26.0 * dp, 16.0 * dp, text_w, Rgba::hex(0xFFFFFF), Weight::Bold);
        for (li, line) in instr_lines.iter().take(2).enumerate() {
            renderer.text(
                gl,
                &mut ui_batch,
                line,
                text_x,
                card_y + 45.5 * dp + li as f32 * 15.5 * dp,
                12.2 * dp,
                text_w,
                Rgba::hex(0xFFFFFF).with_alpha(0.92),
                Weight::Regular,
            );
        }

        // Sub-strip: step progress on left + compass orientation badge on right
        let dir_txt = format!(
            "{} • {:.0}° {}",
            if self.nav_heading_up { "Heading-Up" } else { "North-Up" },
            hdg,
            Self::cardinal_8(hdg)
        );
        let dir_w = renderer.measure(&dir_txt, 9.8 * dp, 150.0 * dp, Weight::Bold);
        let sub_left_w = (card_w - dir_w - 30.0 * dp).max(90.0 * dp);
        renderer.text(
            gl,
            &mut ui_batch,
            &banner.sub,
            card_x + 12.0 * dp,
            hdr_sub_r.y + 17.0 * dp,
            9.8 * dp,
            sub_left_w,
            Rgba::hex(0xFFFFFF).with_alpha(0.86),
            Weight::Regular,
        );
        renderer.text(
            gl,
            &mut ui_batch,
            &dir_txt,
            card_x + card_w - dir_w - 12.0 * dp,
            hdr_sub_r.y + 17.0 * dp,
            9.8 * dp,
            dir_w + 4.0 * dp,
            Rgba::hex(0x6EE7B7),
            Weight::Bold,
        );

        // 3b. Floating Right-Side Action Controls (Heading-Up/North, Voice/Mute, +, -, Theme)
        let mut cy_btn = card_y + card_h + 14.0 * dp;
        let rx_edge = sw - 12.0 * dp;

        // Compass mode toggle pill: Head↑ / North
        let comp_w = 56.0 * dp;
        let comp_h = 34.0 * dp;
        let comp_r = Rect::new(rx_edge - comp_w, cy_btn, comp_w, comp_h);
        if self.nav_heading_up {
            ui_batch.rect(comp_r, Rgba::hex(0x2563EB).with_alpha(0.95), comp_h * 0.5);
            ui_batch.outline(comp_r, Rgba::hex(0xFFFFFF).with_alpha(0.35), comp_h * 0.5, 1.0 * dp);
        } else {
            ui_batch.glass(comp_r, comp_h * 0.5, pal.glass_tint, dark, dp, Live::default());
        }
        let comp_lbl = if self.nav_heading_up { "Head↑" } else { "North" };
        let ctw = renderer.measure(comp_lbl, 10.5 * dp, comp_w - 6.0 * dp, Weight::Bold);
        renderer.text(
            gl,
            &mut ui_batch,
            comp_lbl,
            comp_r.x + (comp_r.w - ctw) * 0.5,
            comp_r.y + 21.0 * dp,
            10.5 * dp,
            comp_w - 6.0 * dp,
            if self.nav_heading_up { Rgba::hex(0xFFFFFF) } else { pal.text },
            Weight::Bold,
        );
        self.hits.push(HitBox { rect: comp_r, action: Action::ToggleNavHeadingUp });
        cy_btn += comp_h + 8.0 * dp;

        // Voice / Mute pill
        let mut_r = Rect::new(rx_edge - comp_w, cy_btn, comp_w, comp_h);
        if !banner.muted {
            ui_batch.rect(mut_r, Rgba::hex(0x059669).with_alpha(0.95), comp_h * 0.5);
            ui_batch.outline(mut_r, Rgba::hex(0xFFFFFF).with_alpha(0.30), comp_h * 0.5, 1.0 * dp);
        } else {
            ui_batch.glass(mut_r, comp_h * 0.5, pal.glass_tint, dark, dp, Live::default());
        }
        let mut_lbl = if banner.muted { "Muted" } else { "Voice" };
        let mtw = renderer.measure(mut_lbl, 10.5 * dp, comp_w - 6.0 * dp, Weight::Bold);
        renderer.text(
            gl,
            &mut ui_batch,
            mut_lbl,
            mut_r.x + (mut_r.w - mtw) * 0.5,
            mut_r.y + 21.0 * dp,
            10.5 * dp,
            comp_w - 6.0 * dp,
            if !banner.muted { Rgba::hex(0xFFFFFF) } else { pal.text },
            Weight::Bold,
        );
        self.hits.push(HitBox { rect: mut_r, action: Action::ToggleGuideMute });
        cy_btn += comp_h + 8.0 * dp;

        // Zoom + / - circular glass buttons
        let z_sz = 38.0 * dp;
        for (lbl, act) in [("+", Action::ZoomIn), ("-", Action::ZoomOut)] {
            let zr = Rect::new(rx_edge - z_sz, cy_btn, z_sz, z_sz);
            ui_batch.glass(zr, z_sz * 0.5, pal.glass_tint, dark, dp, Live::default());
            let zw = renderer.measure(lbl, 16.0 * dp, z_sz - 6.0 * dp, Weight::Bold);
            renderer.text(gl, &mut ui_batch, lbl, zr.x + (zr.w - zw) * 0.5, zr.y + 24.5 * dp, 16.0 * dp, z_sz - 6.0 * dp, pal.text, Weight::Bold);
            self.hits.push(HitBox { rect: zr, action: act });
            cy_btn += z_sz + 8.0 * dp;
        }

        // Theme toggle pill (White / AMOLED)
        let th_lbl = if dark { "White" } else { "AMOLED" };
        let th_w = 56.0 * dp;
        let th_h = 30.0 * dp;
        let th_r = Rect::new(rx_edge - th_w, cy_btn, th_w, th_h);
        ui_batch.glass(th_r, th_h * 0.5, pal.glass_tint, dark, dp, Live::default());
        let thtw = renderer.measure(th_lbl, 9.8 * dp, th_w - 6.0 * dp, Weight::Bold);
        renderer.text(gl, &mut ui_batch, th_lbl, th_r.x + (th_r.w - thtw) * 0.5, th_r.y + 18.8 * dp, 9.8 * dp, th_w - 6.0 * dp, pal.text, Weight::Bold);
        self.hits.push(HitBox { rect: th_r, action: Action::ToggleTheme });

        // 3c. Floating Bottom-Left Re-center / Compass Status Pill (just above Bottom Trip Bar)
        let rec_y = map_rect.h - 46.0 * dp;
        if !self.nav_follow_user {
            let rec_w = 112.0 * dp;
            let rec_h = 34.0 * dp;
            let rec_r = Rect::new(12.0 * dp, rec_y, rec_w, rec_h);
            ui_batch.rect(rec_r, Rgba::hex(0x2563EB), rec_h * 0.5);
            ui_batch.outline(rec_r, Rgba::hex(0xFFFFFF).with_alpha(0.5), rec_h * 0.5, 1.2 * dp);
            let rtw = renderer.measure("◎ Re-center", 11.2 * dp, rec_w - 10.0 * dp, Weight::Bold);
            renderer.text(gl, &mut ui_batch, "◎ Re-center", rec_r.x + (rec_r.w - rtw) * 0.5, rec_r.y + 21.5 * dp, 11.2 * dp, rec_w - 10.0 * dp, Rgba::hex(0xFFFFFF), Weight::Bold);
            self.hits.push(HitBox { rect: rec_r, action: Action::NavRecenter });
        } else {
            let live_lbl = format!(
                "{} • {:.0}° {}",
                if self.gps_live { "GPS" } else { "Nav" },
                hdg,
                Self::cardinal_8(hdg)
            );
            let st_w = (renderer.measure(&live_lbl, 10.2 * dp, 160.0 * dp, Weight::Bold) + 30.0 * dp).clamp(112.0 * dp, 170.0 * dp);
            let st_h = 32.0 * dp;
            let st_r = Rect::new(12.0 * dp, rec_y + 2.0 * dp, st_w, st_h);
            ui_batch.glass(st_r, st_h * 0.5, pal.glass_tint, dark, dp, Live::default());
            ui_batch.circle(st_r.x + 13.0 * dp, st_r.y + st_h * 0.5, 4.2 * dp, Rgba::hex(0x10B981));
            renderer.text(gl, &mut ui_batch, &live_lbl, st_r.x + 23.0 * dp, st_r.y + 20.0 * dp, 10.2 * dp, st_w - 28.0 * dp, pal.text, Weight::Bold);
            self.hits.push(HitBox { rect: st_r, action: Action::NavRecenter });
        }

        // 3d. Compact Bottom Trip Bar (Google Maps Style — solid AMOLED Black / Pure White)
        let bar_r = Rect::new(0.0, map_rect.h, sw, bottom_h);
        ui_batch.rect(bar_r, pal.bg, 0.0);
        ui_batch.line(0.0, bar_r.y, sw, bar_r.y, 1.0 * dp, pal.border);

        let btn_h = 36.0 * dp;
        let btn_y = bar_r.y + 19.0 * dp;
        let gap = 6.0 * dp;
        let done_w = 50.0 * dp;
        let chat_w = 50.0 * dp;
        let next_w = 46.0 * dp;
        let prev_w = 30.0 * dp;

        let done_r = Rect::new(sw - 12.0 * dp - done_w, btn_y, done_w, btn_h);
        let chat_r = Rect::new(done_r.x - gap - chat_w, btn_y, chat_w, btn_h);
        let next_r = Rect::new(chat_r.x - gap - next_w, btn_y, next_w, btn_h);
        let prev_r = Rect::new(next_r.x - gap - prev_w, btn_y, prev_w, btn_h);

        // Left ETA & target summary
        let info_w = (prev_r.x - 22.0 * dp).max(90.0 * dp);
        let eta_col = if dark { Rgba::hex(0x34D399) } else { Rgba::hex(0x047857) };
        renderer.text(gl, &mut ui_batch, &banner.eta_label, 14.0 * dp, bar_r.y + 30.0 * dp, 15.5 * dp, info_w, eta_col, Weight::Bold);
        let target_line = format!("Step {}/{} • → {}", banner.step_idx + 1, banner.step_count, banner.target_name);
        renderer.text(gl, &mut ui_batch, &target_line, 14.0 * dp, bar_r.y + 51.0 * dp, 10.8 * dp, info_w, pal.muted, Weight::Regular);

        // < button
        let has_prev = banner.step_idx > 0;
        ui_batch.rect(prev_r, if has_prev { pal.surface_2 } else { pal.surface_2.with_alpha(0.42) }, 11.0 * dp);
        ui_batch.outline(prev_r, pal.border, 11.0 * dp, 1.0 * dp);
        let ptw = renderer.measure("<", 12.5 * dp, prev_w - 4.0, Weight::Bold);
        renderer.text(gl, &mut ui_batch, "<", prev_r.x + (prev_r.w - ptw) * 0.5, prev_r.y + 22.5 * dp, 12.5 * dp, prev_w - 4.0, if has_prev { pal.text } else { pal.muted }, Weight::Bold);
        if has_prev {
            self.hits.push(HitBox { rect: prev_r, action: Action::GuidePrevStep });
        }

        // Next button
        let has_next = banner.step_idx + 1 < banner.step_count;
        ui_batch.rect(next_r, if has_next { Rgba::hex(0x2563EB) } else { pal.surface_2.with_alpha(0.42) }, 11.0 * dp);
        let ntw = renderer.measure("Next", 11.0 * dp, next_w - 4.0, Weight::Bold);
        renderer.text(gl, &mut ui_batch, "Next", next_r.x + (next_r.w - ntw) * 0.5, next_r.y + 22.2 * dp, 11.0 * dp, next_w - 4.0, if has_next { Rgba::hex(0xFFFFFF) } else { pal.muted }, Weight::Bold);
        if has_next {
            self.hits.push(HitBox { rect: next_r, action: Action::GuideNextStep });
        }

        // Chat button (exits full-screen nav back to split Chat + Map while keeping Saved Trip active)
        ui_batch.rect(chat_r, pal.surface_2, 11.0 * dp);
        ui_batch.outline(chat_r, pal.border, 11.0 * dp, 1.0 * dp);
        let chtw = renderer.measure("Chat", 11.0 * dp, chat_w - 4.0, Weight::Bold);
        renderer.text(gl, &mut ui_batch, "Chat", chat_r.x + (chat_r.w - chtw) * 0.5, chat_r.y + 22.2 * dp, 11.0 * dp, chat_w - 4.0, pal.text, Weight::Bold);
        self.hits.push(HitBox { rect: chat_r, action: Action::ExitNavMode });

        // Done button (red — deletes saved trip & exits nav)
        ui_batch.rect(done_r, Rgba::hex(0xDC2626), 11.0 * dp);
        let dtw = renderer.measure("Done", 11.0 * dp, done_w - 4.0, Weight::Bold);
        renderer.text(gl, &mut ui_batch, "Done", done_r.x + (done_r.w - dtw) * 0.5, done_r.y + 22.2 * dp, 11.0 * dp, done_w - 4.0, Rgba::hex(0xFFFFFF), Weight::Bold);
        self.hits.push(HitBox { rect: done_r, action: Action::DeleteSavedTrip });

        // --- 7. Optional Offline DB & Auto-Update Interval Modal ---
        if self.db_modal_open {
            self.hits.clear();
            ui_batch.rect(Rect::new(0.0, 0.0, sw, sh), Rgba::hex(0x000000).with_alpha(if dark { 0.68 } else { 0.42 }), 0.0);

            let mw = (sw - 28.0 * dp).min(380.0 * dp);
            let show_ai_sec = self.model_download_dir.is_some();
            let mh = if show_ai_sec { 386.0 * dp } else { 264.0 * dp };
            let mx = (sw - mw) * 0.5;
            let my = (self.safe_top + 48.0 * dp).min((sh - mh - 80.0 * dp).max(self.safe_top + 12.0 * dp));
            let mr = Rect::new(mx, my, mw, mh);

            ui_batch.rect(mr, pal.surface, 16.0 * dp);
            ui_batch.outline(mr, pal.border_strong.with_alpha(0.35), 16.0 * dp, 1.2 * dp);
            // Swallow taps inside the modal card so backdrop taps close it cleanly
            self.hits.push(HitBox { rect: mr, action: Action::SetDbInterval(self.db_prefs.interval_hours) });

            let pad_m = 16.0 * dp;
            let in_w = mw - pad_m * 2.0;

            // Header + Close button
            renderer.text(gl, &mut ui_batch, "Transit Database", mx + pad_m, my + 28.0 * dp, 15.0 * dp, in_w - 36.0 * dp, pal.text, Weight::Bold);
            let close_r = Rect::new(mx + mw - pad_m - 26.0 * dp, my + 12.0 * dp, 26.0 * dp, 26.0 * dp);
            ui_batch.rect(close_r, pal.surface_2, 13.0 * dp);
            ui_batch.outline(close_r, pal.border, 13.0 * dp, 1.0 * dp);
            let xtw = renderer.measure("X", 11.0 * dp, 22.0 * dp, Weight::Bold);
            renderer.text(gl, &mut ui_batch, "X", close_r.x + (close_r.w - xtw) * 0.5, close_r.y + 17.2 * dp, 11.0 * dp, 22.0 * dp, pal.text, Weight::Bold);
            self.hits.push(HitBox { rect: close_r, action: Action::CloseDbModal });

            // Local DB stats & build info
            let (stops_n, routes_n) = self.router.stats();
            let built = if self.db_prefs.installed_built_at.is_empty() {
                "Bundled".to_string()
            } else {
                self.db_prefs.installed_built_at.replace('T', " ").replace('Z', " UTC")
            };
            let stats_line = if self.router.gazetteer_count >= 1000 {
                format!("{stops_n} stops • {routes_n} routes • {}k POIs", self.router.gazetteer_count / 1000)
            } else {
                format!("{stops_n} stops • {routes_n} routes • Auto: {}", interval_label(self.db_prefs.interval_hours))
            };
            let built_line = format!("Built: {built}  •  Checked: {}", format_age(self.db_prefs.last_check_epoch));
            renderer.text(gl, &mut ui_batch, &stats_line, mx + pad_m, my + 52.0 * dp, 11.2 * dp, in_w, pal.text, Weight::Regular);
            renderer.text(gl, &mut ui_batch, &built_line, mx + pad_m, my + 70.0 * dp, 10.0 * dp, in_w, pal.muted, Weight::Regular);

            // Live status pill
            let st_r = Rect::new(mx + pad_m, my + 82.0 * dp, in_w, 30.0 * dp);
            let (st_bg, st_fg) = if self.db_checking {
                (pal.amber_bg, pal.amber_text)
            } else if self.db_status_msg.contains("Updated") || self.db_status_msg.contains("up to date") {
                (pal.green_bg, pal.green_text)
            } else {
                (pal.surface_2, pal.muted)
            };
            ui_batch.rect(st_r, st_bg, 9.0 * dp);
            renderer.text(gl, &mut ui_batch, &self.db_status_msg, st_r.x + 10.0 * dp, st_r.y + 19.2 * dp, 10.6 * dp, in_w - 20.0 * dp, st_fg, Weight::Bold);

            // Auto-update interval pills (Off, 6h, 12h, 24h, 7d)
            renderer.text(gl, &mut ui_batch, "Auto-update interval (no app update needed):", mx + pad_m, my + 132.0 * dp, 10.6 * dp, in_w, pal.muted, Weight::Bold);
            let gap_i = 6.0 * dp;
            let n_int = INTERVAL_OPTIONS.len() as f32;
            let iw = (in_w - gap_i * (n_int - 1.0)) / n_int;
            let iy = my + 142.0 * dp;
            let ih = 32.0 * dp;
            for (idx_i, &(hrs, lbl)) in INTERVAL_OPTIONS.iter().enumerate() {
                let ir = Rect::new(mx + pad_m + idx_i as f32 * (iw + gap_i), iy, iw, ih);
                let active = self.db_prefs.interval_hours == hrs;
                ui_batch.rect(ir, if active { pal.btn_bg } else { pal.surface_2 }, 10.0 * dp);
                ui_batch.outline(ir, if active { pal.btn_bg } else { pal.border }, 10.0 * dp, if active { 1.4 * dp } else { 1.0 * dp });
                let ltw = renderer.measure(lbl, 11.0 * dp, iw - 4.0, Weight::Bold);
                renderer.text(gl, &mut ui_batch, lbl, ir.x + (iw - ltw) * 0.5, ir.y + 20.5 * dp, 11.0 * dp, iw - 4.0, if active { pal.btn_text } else { pal.text }, Weight::Bold);
                self.hits.push(HitBox { rect: ir, action: Action::SetDbInterval(hrs) });
            }

            // Primary "Check & Update Now" button
            let upd_r = Rect::new(mx + pad_m, my + 188.0 * dp, in_w, 38.0 * dp);
            let upd_bg = if self.db_checking { Rgba::hex(0xD97706) } else { Rgba::hex(0x2563EB) };
            ui_batch.rect(upd_r, upd_bg, 11.0 * dp);
            let upd_lbl = if self.db_checking { "Updating database…" } else { "Check & Update Now" };
            let utw = renderer.measure(upd_lbl, 12.0 * dp, in_w - 16.0 * dp, Weight::Bold);
            renderer.text(gl, &mut ui_batch, upd_lbl, upd_r.x + (in_w - utw) * 0.5, upd_r.y + 23.5 * dp, 12.0 * dp, in_w - 16.0 * dp, Rgba::hex(0xFFFFFF), Weight::Bold);
            if !self.db_checking {
                self.hits.push(HitBox { rect: upd_r, action: Action::CheckDbUpdateNow });
            }

            // Footer note
            renderer.text(
                gl,
                &mut ui_batch,
                "GitHub Actions rebuilds GTFS every 6h • OTA ~3 MB gzipped",
                mx + pad_m,
                my + 246.0 * dp,
                9.5 * dp,
                in_w,
                pal.muted,
                Weight::Regular,
            );

            // Optional On-Device AI Model Downloader section (Android)
            if show_ai_sec {
                let sep_y = my + 260.0 * dp;
                ui_batch.line(mx + pad_m, sep_y, mx + mw - pad_m, sep_y, 1.0 * dp, pal.border);
                renderer.text(gl, &mut ui_batch, "On-Device AI Model (Qwen3.5-0.8B v4)", mx + pad_m, sep_y + 20.0 * dp, 12.2 * dp, in_w, pal.text, Weight::Bold);

                // AI status + progress bar
                let ast_r = Rect::new(mx + pad_m, sep_y + 28.0 * dp, in_w, 28.0 * dp);
                let ai_loaded = self.ai_badge.starts_with("Qwen3.5");
                let (ast_bg, ast_fg) = if self.model_downloading {
                    (pal.amber_bg, pal.amber_text)
                } else if ai_loaded {
                    (pal.green_bg, pal.green_text)
                } else {
                    (pal.surface_2, pal.muted)
                };
                ui_batch.rect(ast_r, ast_bg, 8.0 * dp);
                if self.model_downloading && self.model_dl_total > 0 {
                    let frac = (self.model_dl_bytes as f32 / self.model_dl_total as f32).clamp(0.0, 1.0);
                    if frac > 0.01 {
                        let fill_r = Rect::new(ast_r.x, ast_r.y, ast_r.w * frac, ast_r.h);
                        ui_batch.rect(fill_r, Rgba::hex(0xF59E0B).with_alpha(0.28), 8.0 * dp);
                    }
                }
                let status_line = if !self.model_downloading
                    && ai_loaded
                    && !self.ai_badge.contains("Loading")
                    && !self.ai_badge.contains("Updating")
                    && (self.model_dl_status.starts_with("Downloaded")
                        || self.model_dl_status.starts_with("Updated LoRA")
                        || self.model_dl_status.starts_with("Not installed"))
                {
                    format!("Active: {}", self.ai_badge)
                } else {
                    self.model_dl_status.clone()
                };
                renderer.text(gl, &mut ui_batch, &status_line, ast_r.x + 10.0 * dp, ast_r.y + 18.2 * dp, 10.2 * dp, in_w - 20.0 * dp, ast_fg, Weight::Bold);

                // Download / Check Incremental Update / Cancel button
                let modular_ready = self
                    .model_download_dir
                    .as_deref()
                    .is_some_and(has_modular_ai_installed);
                let mdl_r = Rect::new(mx + pad_m, sep_y + 64.0 * dp, in_w, 38.0 * dp);
                let (mdl_bg, mdl_fg, mdl_lbl, mdl_act) = if self.model_downloading {
                    (Rgba::hex(0xDC2626), Rgba::hex(0xFFFFFF), "Cancel AI Download", Action::CancelModelDownload)
                } else if modular_ready {
                    (Rgba::hex(0x2563EB), Rgba::hex(0xFFFFFF), "Check AI Update (~19 MB LoRA)", Action::StartModelDownload)
                } else if ai_loaded {
                    (pal.surface_2, pal.text, "Switch to Modular AI (Base + LoRA)", Action::StartModelDownload)
                } else {
                    (Rgba::hex(0x059669), Rgba::hex(0xFFFFFF), "Download AI Model (Base + LoRA)", Action::StartModelDownload)
                };
                ui_batch.rect(mdl_r, mdl_bg, 11.0 * dp);
                if !self.model_downloading && !modular_ready && ai_loaded {
                    ui_batch.outline(mdl_r, pal.border, 11.0 * dp, 1.0 * dp);
                }
                let mtw = renderer.measure(mdl_lbl, 11.8 * dp, in_w - 16.0 * dp, Weight::Bold);
                renderer.text(gl, &mut ui_batch, mdl_lbl, mdl_r.x + (in_w - mtw) * 0.5, mdl_r.y + 23.2 * dp, 11.8 * dp, in_w - 16.0 * dp, mdl_fg, Weight::Bold);
                self.hits.push(HitBox { rect: mdl_r, action: mdl_act });

                renderer.text(
                    gl,
                    &mut ui_batch,
                    "Base downloaded once • Future updates only ~19 MB LoRA",
                    mx + pad_m,
                    sep_y + 116.0 * dp,
                    9.3 * dp,
                    in_w,
                    pal.muted,
                    Weight::Regular,
                );
            }
        }

        renderer.draw_layer(gl, &ui_batch, (screen.0 as i32, screen.1 as i32), false);
    }

    pub fn draw(&mut self, gl: &Gl, renderer: &mut Renderer, screen: (u32, u32), scale: f32) {
        renderer.begin_frame();
        self.poll_async(gl);

        let dz = self.target_zoom - self.zoom;
        if dz.abs() > 0.0015 {
            self.zoom += dz * 0.30;
            self.last_camera_move = Instant::now();
        } else if dz.abs() > 0.0 {
            self.zoom = self.target_zoom;
        }

        let (sw, sh) = (screen.0 as f32, screen.1 as f32);
        let dp = scale.max(1.0);
        if (self.last_dp - dp).abs() > 0.05 {
            let old_dp = self.last_dp;
            self.last_dp = dp;
            // If nav mode was entered before the first draw (e.g. CLI --guide), adjust zoom for actual display density!
            if self.is_nav_mode() && old_dp <= 1.01 && dp > 1.2 {
                let is_walk = self.saved_trip.as_ref().is_some_and(|g| g.walk_polyline().is_some());
                let z = self.nav_default_zoom(is_walk);
                self.zoom = z;
                self.target_zoom = z;
                self.nav_dirty = true;
            }
        }
        if (self.label_widths_dp - dp).abs() > 0.05 {
            self.label_widths.clear();
            self.label_widths_dp = dp;
        }
        let pal = palette_for(self.theme);
        let dark = self.theme == MapTheme::AmoledBlack;
        self.hits.clear();

        if self.is_nav_mode() {
            self.draw_nav_mode(gl, renderer, screen, dp, dark, &pal);
            return;
        }

        let portrait = sh > sw * 1.08;
        let (panel_rect, map_rect) = if portrait {
            let mh = (sh * 0.38).round();
            (Rect::new(0.0, mh, sw, sh - mh), Rect::new(0.0, 0.0, sw, mh))
        } else {
            let pw = (420.0 * dp).min(sw * 0.42).round();
            (Rect::new(0.0, 0.0, pw, sh), Rect::new(pw, 0.0, sw - pw, sh))
        };
        if (self.map_rect.w - map_rect.w).abs() > 1.0 || (self.map_rect.h - map_rect.h).abs() > 1.0 {
            self.map_rect = map_rect;
            if self.current_route.is_some() {
                self.fit_current_route();
            }
            self.overlay_force_rebuild = true;
        }
        self.map_rect = map_rect;

        // 1. Clear GPU framebuffer
        gpu::clear(gl, (screen.0 as i32, screen.1 as i32));

        // 2. Draw visible offline PMTiles basemap tiles (async workers + parent fallback + razor-sharp vector overzoom up to z=19!)
        let z_int = (self.zoom.floor() as i32).clamp(9, 19) as u8;
        let tile_scale = 2.0_f64.powf(self.zoom - z_int as f64);
        let tile_screen_px = 256.0 * tile_scale;
        let world_cx = lon_to_world_x(self.center_lon, self.zoom);
        let world_cy = lat_to_world_y(self.center_lat, self.zoom);
        let map_cx = map_rect.x as f64 + map_rect.w as f64 * 0.5;
        let map_cy = map_rect.y as f64 + map_rect.h as f64 * 0.5;

        let min_tx = (((world_cx - map_rect.w as f64 * 0.5) / tile_screen_px).floor() as i64).max(0) as u32;
        let max_tx = (((world_cx + map_rect.w as f64 * 0.5) / tile_screen_px).ceil() as i64).max(0) as u32;
        let min_ty = (((world_cy - map_rect.h as f64 * 0.5) / tile_screen_px).floor() as i64).max(0) as u32;
        let max_ty = (((world_cy + map_rect.h as f64 * 0.5) / tile_screen_px).ceil() as i64).max(0) as u32;

        let mut vis_exact: Vec<(TileKey, u32, u32)> = Vec::new();
        let mut fallback_parents: Vec<(TileKey, u8, u32, u32)> = Vec::new();
        let mut seen_parents: HashSet<TileKey> = HashSet::new();

        for ty in min_ty..=max_ty {
            for tx in min_tx..=max_tx {
                let k = TileKey { z: z_int, x: tx, y: ty, theme: self.theme };
                if self.tile_cache.contains_key(&k) {
                    vis_exact.push((k, tx, ty));
                } else {
                    self.request_tile_async(k);
                    let mut found_parent = false;
                    for shift in 1..=(z_int.saturating_sub(9)) {
                        let pz = z_int - shift;
                        let ptx = tx >> shift;
                        let pty = ty >> shift;
                        let pk = TileKey { z: pz, x: ptx, y: pty, theme: self.theme };
                        if self.tile_cache.contains_key(&pk) {
                            if seen_parents.insert(pk) {
                                fallback_parents.push((pk, pz, ptx, pty));
                            }
                            found_parent = true;
                            break;
                        }
                    }
                    if !found_parent && z_int < 19 {
                        let cz = z_int + 1;
                        for dy in 0..2u32 {
                            for dx in 0..2u32 {
                                let ck = TileKey { z: cz, x: tx * 2 + dx, y: ty * 2 + dy, theme: self.theme };
                                if self.tile_cache.contains_key(&ck) && seen_parents.insert(ck) {
                                    fallback_parents.push((ck, cz, tx * 2 + dx, ty * 2 + dy));
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut tile_draws: Vec<(&PageTile, Rect)> = Vec::with_capacity(fallback_parents.len() + vis_exact.len());
        let mut all_labels: Vec<PlaceLabel> = Vec::new();

        for &(pk, pz, ptx, pty) in &fallback_parents {
            if let Some(ct) = self.tile_cache.get(&pk) {
                let p_px = 256.0 * 2.0_f64.powf(self.zoom - pz as f64);
                let rx = (map_cx + (ptx as f64 * p_px - world_cx)) as f32;
                let ry = (map_cy + (pty as f64 * p_px - world_cy)) as f32;
                let sz = p_px as f32 + 0.5;
                tile_draws.push((&ct.gpu_tile, Rect::new(rx, ry, sz, sz)));
                all_labels.extend(ct.labels.iter().cloned());
            }
        }
        for &(k, tx, ty) in &vis_exact {
            if let Some(ct) = self.tile_cache.get(&k) {
                let rx = (map_cx + (tx as f64 * tile_screen_px - world_cx)) as f32;
                let ry = (map_cy + (ty as f64 * tile_screen_px - world_cy)) as f32;
                let sz = tile_screen_px as f32 + 0.5;
                tile_draws.push((&ct.gpu_tile, Rect::new(rx, ry, sz, sz)));
                all_labels.extend(ct.labels.iter().cloned());
            }
        }
        if !tile_draws.is_empty() {
            self.page_draw.draw(gl, screen, &tile_draws, 1.0);
        }

        // 3. World-anchored GPU route overlay
        let res_scale = (1.35 / dp as f64).clamp(0.45, 1.0);
        let ow = ((map_rect.w as f64 * res_scale).round() as u32).max(1);
        let oh = ((map_rect.h as f64 * res_scale).round() as u32).max(1);
        let need_alloc = match &self.overlay_tile {
            Some((tw, th, _)) => *tw != ow || *th != oh,
            None => true,
        };
        if need_alloc {
            if let Some((_, _, old)) = self.overlay_tile.take() {
                gpu::delete_tile(gl, old);
            }
            let ft = gpu::frame_tile(gl, ow, oh);
            self.overlay_tile = Some((ow, oh, ft));
            self.overlay_force_rebuild = true;
        }

        let gesture_settled = !self.dragging_map
            && (self.target_zoom - self.zoom).abs() <= 0.002
            && self.last_camera_move.elapsed() >= Duration::from_millis(95);
        let zoom_drift_big = self
            .overlay_anchor
            .map(|a| (self.zoom - a.zoom).abs() > 0.85)
            .unwrap_or(true);
        let should_rasterize_overlay = self.overlay_force_rebuild
            || self.overlay_anchor.is_none()
            || (self.overlay_needs_settled_refresh() && (gesture_settled || zoom_drift_big));

        if should_rasterize_overlay {
            let opt_ref = self.current_route.as_ref().and_then(|r| r.options.get(self.selected_opt));
            let walk_poly = self.saved_trip.as_ref().and_then(|g| g.walk_polyline());
            let rgba = rasterize_route_overlay(
                ow,
                oh,
                self.center_lon,
                self.center_lat,
                self.zoom,
                self.theme,
                opt_ref,
                walk_poly,
                res_scale,
            );
            if let Some((_, _, tile)) = &self.overlay_tile {
                gpu::write_frame(gl, tile, ow, oh, &rgba);
            }
            self.overlay_anchor = Some(OverlayAnchor {
                center_lon: self.center_lon,
                center_lat: self.center_lat,
                zoom: self.zoom,
                map_w: map_rect.w,
                map_h: map_rect.h,
                theme: self.theme,
            });
            self.overlay_force_rebuild = false;
        }

        if let (Some((_, _, tile)), Some(anc)) = (&self.overlay_tile, self.overlay_anchor) {
            let scale_f = 2.0_f64.powf(self.zoom - anc.zoom);
            let dst_w = anc.map_w as f64 * scale_f;
            let dst_h = anc.map_h as f64 * scale_f;
            let ov_cx = map_cx + (lon_to_world_x(anc.center_lon, self.zoom) - world_cx);
            let ov_cy = map_cy + (lat_to_world_y(anc.center_lat, self.zoom) - world_cy);
            let dst = Rect::new(
                (ov_cx - dst_w * 0.5) as f32,
                (ov_cy - dst_h * 0.5) as f32,
                dst_w as f32,
                dst_h as f32,
            );
            self.page_draw.draw(gl, screen, &[(tile, dst)], 1.0);
        }

        let to_scr = |lon: f64, lat: f64| -> (f32, f32) {
            let sx = (map_cx + (lon_to_world_x(lon, self.zoom) - world_cx)) as f32;
            let sy = (map_cy + (lat_to_world_y(lat, self.zoom) - world_cy)) as f32;
            (sx, sy)
        };

        // 4. Map labels + GPS dot + Route pins
        let mut map_batch = Batch::new();
        all_labels.sort_by_key(|l| l.rank);
        let mut placed_boxes: Vec<Rect> = Vec::new();
        let mut seen_names = HashSet::new();
        for lbl in &all_labels {
            if !seen_names.insert(lbl.name.clone()) {
                continue;
            }
            let (sx, sy) = to_scr(lbl.lon, lbl.lat);
            if !map_rect.contains(sx, sy) {
                continue;
            }
            let em = match lbl.rank {
                0 => 14.5 * dp,
                1 => 11.5 * dp,
                _ => 10.0 * dp,
            };
            let wt = if lbl.rank == 0 { Weight::Bold } else { Weight::Regular };
            let cache_key = (lbl.name.clone(), lbl.rank);
            let w = *self
                .label_widths
                .entry(cache_key)
                .or_insert_with(|| renderer.measure(&lbl.name, em, 160.0 * dp, wt));
            let b = Rect::new(sx - w * 0.5 - 4.0, sy - em * 0.8, w + 8.0, em + 6.0);
            if placed_boxes.iter().any(|p| !(b.x + b.w < p.x || p.x + p.w < b.x || b.y + b.h < p.y || p.y + p.h < b.y)) {
                continue;
            }
            placed_boxes.push(b);
            renderer.text(gl, &mut map_batch, &lbl.name, sx - w * 0.5 + 1.0, sy + 1.0, em, 160.0 * dp, pal.label_halo, wt);
            renderer.text(gl, &mut map_batch, &lbl.name, sx - w * 0.5, sy, em, 160.0 * dp, pal.label_text, wt);
            if placed_boxes.len() >= 22 {
                break;
            }
        }

        if let Some([glon, glat]) = self.gps_coord {
            let (gx, gy) = to_scr(glon, glat);
            if map_rect.contains(gx, gy) {
                map_batch.circle(gx, gy, 14.0 * dp, Rgba::hex(0x2563EB).with_alpha(0.24));
                if let Some(hdg) = self.heading_deg {
                    let rad = (hdg as f32 - 90.0).to_radians();
                    let hx = gx + rad.cos() * 14.5 * dp;
                    let hy = gy + rad.sin() * 14.5 * dp;
                    map_batch.line(gx, gy, hx, hy, 3.2 * dp, Rgba::hex(0x38BDF8));
                    map_batch.circle(hx, hy, 2.8 * dp, Rgba::hex(0x38BDF8));
                }
                map_batch.circle(gx, gy, 7.5 * dp, Rgba::hex(0xFFFFFF));
                map_batch.circle(gx, gy, 5.2 * dp, Rgba::hex(0x2563EB));
            }
        }

        // Pin for active Saved Trip Guidance walking target
        if let Some((label, [tlon, tlat])) = self.saved_trip.as_ref().and_then(|g| {
            if g.walk_polyline().is_some() { g.target_pin() } else { None }
        }) {
            let (px, py) = to_scr(tlon, tlat);
            if map_rect.contains(px, py) {
                let em = 11.0 * dp;
                let tw = renderer.measure(label, em, 160.0 * dp, Weight::Bold);
                let pw = tw + 14.0 * dp;
                let ph = 22.0 * dp;
                let r = Rect::new(px - pw * 0.5, py - ph - 8.0 * dp, pw, ph);
                map_batch.circle(px, py, 5.2 * dp, Rgba::hex(0xFFFFFF));
                map_batch.circle(px, py, 3.4 * dp, Rgba::hex(0x2563EB));
                map_batch.rect(r, Rgba::hex(0x2563EB), 7.0 * dp);
                map_batch.outline(r, Rgba::hex(0xFFFFFF).with_alpha(0.9), 7.0 * dp, 1.4 * dp);
                renderer.text(gl, &mut map_batch, label, r.x + 7.0 * dp, r.y + ph * 0.72, em, 160.0 * dp, Rgba::hex(0xFFFFFF), Weight::Bold);
            }
        }

        if let Some(res) = &self.current_route {
            let mut draw_pin = |lon: f64, lat: f64, label: &str, col: Rgba| {
                let (px, py) = to_scr(lon, lat);
                if !map_rect.contains(px, py) {
                    return;
                }
                let em = 11.0 * dp;
                let tw = renderer.measure(label, em, 160.0 * dp, Weight::Bold);
                let pw = tw + 14.0 * dp;
                let ph = 22.0 * dp;
                let r = Rect::new(px - pw * 0.5, py - ph - 8.0 * dp, pw, ph);
                map_batch.circle(px, py, 5.0 * dp, Rgba::hex(0xFFFFFF));
                map_batch.circle(px, py, 3.2 * dp, col);
                map_batch.rect(r, col, 7.0 * dp);
                map_batch.outline(r, Rgba::hex(0xFFFFFF).with_alpha(0.9), 7.0 * dp, 1.4 * dp);
                renderer.text(gl, &mut map_batch, label, r.x + 7.0 * dp, r.y + ph * 0.72, em, 160.0 * dp, Rgba::hex(0xFFFFFF), Weight::Bold);
            };
            if let Some(opt) = res.options.get(self.selected_opt) {
                for td in &opt.transfers_detail {
                    if td.transfer_type != "waypoint" {
                        draw_pin(td.from_coord[0], td.from_coord[1], &td.from_stop, Rgba::hex(0xD97706));
                    }
                }
                for td in &opt.transfers_detail {
                    if td.transfer_type == "waypoint" {
                        draw_pin(td.from_coord[0], td.from_coord[1], &td.from_stop, Rgba::hex(0x0284C7));
                    }
                }
            }
            draw_pin(res.origin_coord[0], res.origin_coord[1], &res.origin, Rgba::hex(0x059669));
            draw_pin(res.destination_coord[0], res.destination_coord[1], &res.destination, Rgba::hex(0xDC2626));
        }
        renderer.draw_layer(gl, &map_batch, (screen.0 as i32, screen.1 as i32), false);

        // 5. Frosted glass Map HUD (clean: Offline/GPS + Theme + Fit + GPS/+/-)
        let hud_y = map_rect.y + self.safe_top + 12.0 * dp;
        let hud_top = Rect::new(map_rect.x + 12.0 * dp, hud_y - 2.0 * dp, map_rect.w - 24.0 * dp, 40.0 * dp);
        let zoom_box = Rect::new(map_rect.x + map_rect.w - 48.0 * dp, map_rect.y + map_rect.h - 130.0 * dp, 38.0 * dp, 118.0 * dp);
        let mut ui_batch = Batch::new();
        renderer.capture_backdrop_over(gl, &mut ui_batch, (screen.0 as i32, screen.1 as i32), &[hud_top, zoom_box]);

        let pill_txt = if portrait {
            if self.gps_live { "GPS" } else { "No GPS" }
        } else if self.gps_live {
            "GPS Lock"
        } else {
            "Searching GPS"
        };
        let status_pill_w = (renderer.measure(pill_txt, 11.2 * dp, 140.0 * dp, Weight::Bold) + 36.0 * dp)
            .clamp(62.0 * dp, 148.0 * dp);
        let status_pill = Rect::new(map_rect.x + 12.0 * dp, hud_y, status_pill_w, 34.0 * dp);
        ui_batch.glass(status_pill, status_pill.h * 0.5, pal.glass_tint, dark, dp, Live::default());
        let dot_col = if self.gps_live { Rgba::hex(0x10B981) } else { Rgba::hex(0x94A3B8) };
        ui_batch.circle(status_pill.x + 14.0 * dp, status_pill.y + 17.0 * dp, 4.5 * dp, dot_col);
        renderer.text(gl, &mut ui_batch, pill_txt, status_pill.x + 25.0 * dp, status_pill.y + 21.5 * dp, 11.2 * dp, status_pill_w - 30.0 * dp, pal.text, Weight::Bold);
        self.hits.push(HitBox { rect: status_pill, action: Action::CenterGps });

        let theme_lbl = if dark { "White" } else { "AMOLED" };
        let mut rx = map_rect.x + map_rect.w - 12.0 * dp;
        let mut add_hud_pill = |label: &str, w: f32, act: Action| {
            rx -= w;
            let r = Rect::new(rx, hud_y, w, 34.0 * dp);
            ui_batch.glass(r, r.h * 0.5, pal.glass_tint, dark, dp, Live::default());
            let tw = renderer.measure(label, 11.5 * dp, w - 8.0, Weight::Bold);
            renderer.text(gl, &mut ui_batch, label, r.x + (w - tw) * 0.5, r.y + 21.5 * dp, 11.5 * dp, w - 8.0, pal.text, Weight::Bold);
            self.hits.push(HitBox { rect: r, action: act });
            rx -= 7.0 * dp;
        };
        let use_2027 = self.filters.tariff_mode.is_2027_effective();
        let cutover_live = TariffMode::is_2027_cutover_reached();
        let sim_lbl = if use_2027 {
            if cutover_live { "2027" } else { "✓ 2027" }
        } else if cutover_live {
            "2026"
        } else {
            "2027"
        };
        if portrait {
            add_hud_pill("Fit", 40.0 * dp, Action::FitRoute);
            add_hud_pill(theme_lbl, 60.0 * dp, Action::ToggleTheme);
            let db_lbl = if self.db_checking { "DB…" } else { "DB" };
            add_hud_pill(db_lbl, 38.0 * dp, Action::ToggleDbModal);
            // Compact 1-tap 2 Jan 2027 Tariff Simulator pill (highlighted amber when simulating 2027!)
            let sim_w = if use_2027 && !cutover_live { 58.0 * dp } else { 46.0 * dp };
            rx -= sim_w;
            let sr = Rect::new(rx, hud_y, sim_w, 34.0 * dp);
            if use_2027 {
                let bg = if cutover_live { Rgba::hex(0x059669) } else { Rgba::hex(0xD97706) };
                ui_batch.rect(sr, bg, sr.h * 0.5);
                ui_batch.outline(sr, Rgba::hex(0xFFFFFF).with_alpha(0.45), sr.h * 0.5, 1.0 * dp);
                let tw = renderer.measure(sim_lbl, 11.0 * dp, sim_w - 6.0, Weight::Bold);
                renderer.text(gl, &mut ui_batch, sim_lbl, sr.x + (sim_w - tw) * 0.5, sr.y + 21.5 * dp, 11.0 * dp, sim_w - 6.0, Rgba::hex(0xFFFFFF), Weight::Bold);
            } else {
                ui_batch.glass(sr, sr.h * 0.5, pal.glass_tint, dark, dp, Live::default());
                let tw = renderer.measure(sim_lbl, 11.2 * dp, sim_w - 6.0, Weight::Bold);
                renderer.text(gl, &mut ui_batch, sim_lbl, sr.x + (sim_w - tw) * 0.5, sr.y + 21.5 * dp, 11.2 * dp, sim_w - 6.0, pal.text, Weight::Bold);
            }
            self.hits.push(HitBox { rect: sr, action: Action::ToggleTariffSim });
            rx -= 7.0 * dp;

            let bx = map_rect.x + map_rect.w - 46.0 * dp;
            let mut by = map_rect.y + map_rect.h - 42.0 * dp;
            for (lbl, act) in [("-", Action::ZoomOut), ("+", Action::ZoomIn), ("GPS", Action::CenterGps)] {
                let r = Rect::new(bx, by, 34.0 * dp, 34.0 * dp);
                ui_batch.glass(r, r.h * 0.5, pal.glass_tint, dark, dp, Live::default());
                let fsz = if lbl.len() > 1 { 10.0 * dp } else { 14.0 * dp };
                let tw = renderer.measure(lbl, fsz, 30.0 * dp, Weight::Bold);
                renderer.text(gl, &mut ui_batch, lbl, r.x + (r.w - tw) * 0.5, r.y + 21.5 * dp, fsz, 30.0 * dp, pal.text, Weight::Bold);
                self.hits.push(HitBox { rect: r, action: act });
                by -= 40.0 * dp;
            }
        } else {
            add_hud_pill("+", 34.0 * dp, Action::ZoomIn);
            add_hud_pill("-", 34.0 * dp, Action::ZoomOut);
            add_hud_pill("Fit", 46.0 * dp, Action::FitRoute);
            add_hud_pill(theme_lbl, 68.0 * dp, Action::ToggleTheme);
            let db_lbl = if self.db_checking { "DB…" } else { "DB" };
            add_hud_pill(db_lbl, 44.0 * dp, Action::ToggleDbModal);
            let sim_w = if use_2027 && !cutover_live { 74.0 * dp } else { 60.0 * dp };
            rx -= sim_w;
            let sr = Rect::new(rx, hud_y, sim_w, 34.0 * dp);
            let d_lbl = if use_2027 && !cutover_live { "✓ Sim 2027" } else { sim_lbl };
            if use_2027 {
                let bg = if cutover_live { Rgba::hex(0x059669) } else { Rgba::hex(0xD97706) };
                ui_batch.rect(sr, bg, sr.h * 0.5);
                let tw = renderer.measure(d_lbl, 11.0 * dp, sim_w - 8.0, Weight::Bold);
                renderer.text(gl, &mut ui_batch, d_lbl, sr.x + (sim_w - tw) * 0.5, sr.y + 21.5 * dp, 11.0 * dp, sim_w - 8.0, Rgba::hex(0xFFFFFF), Weight::Bold);
            } else {
                ui_batch.glass(sr, sr.h * 0.5, pal.glass_tint, dark, dp, Live::default());
                let tw = renderer.measure(d_lbl, 11.2 * dp, sim_w - 8.0, Weight::Bold);
                renderer.text(gl, &mut ui_batch, d_lbl, sr.x + (sim_w - tw) * 0.5, sr.y + 21.5 * dp, 11.2 * dp, sim_w - 8.0, pal.text, Weight::Bold);
            }
            self.hits.push(HitBox { rect: sr, action: Action::ToggleTariffSim });
            rx -= 7.0 * dp;
        }

        // 5b. Persistent Saved Trip Voice Guidance Banner (Step-by-step Walk + Bus/Train + Delete when Done)
        if let Some(banner) = self.saved_trip.as_ref().map(|g| g.banner(self.gps_coord)) {
            let bw = (map_rect.w - (if portrait { 66.0 * dp } else { 32.0 * dp })).min(420.0 * dp);
            let bh = 74.0 * dp;
            let br = Rect::new(map_rect.x + 12.0 * dp, map_rect.y + map_rect.h - bh - 10.0 * dp, bw, bh);
            let (b_bg, b_border, b_fg, b_sub) = if dark {
                (Rgba::hex(0x0B1A33).with_alpha(0.95), Rgba::hex(0x2563EB), Rgba::hex(0xFFFFFF), Rgba::hex(0x93C5FD))
            } else {
                (Rgba::hex(0xEFF6FF).with_alpha(0.97), Rgba::hex(0x2563EB), Rgba::hex(0x0F172A), Rgba::hex(0x1D4ED8))
            };
            ui_batch.rect(br, b_bg, 14.0 * dp);
            ui_batch.outline(br, b_border, 14.0 * dp, 1.3 * dp);

            // Step icon badge (font-independent geometric vector icon!)
            let ab = Rect::new(br.x + 9.0 * dp, br.y + 10.0 * dp, 38.0 * dp, 38.0 * dp);
            ui_batch.rect(ab, if banner.is_walk { Rgba::hex(0x2563EB) } else { Rgba::hex(0x059669) }, 11.0 * dp);
            Self::draw_nav_turn_icon(&mut ui_batch, gl, renderer, ab, banner.arrow, dp);

            // Top-right compact Nav + Voice/Mute + Done (delete) controls
            let done_w = 38.0 * dp;
            let mute_w = 38.0 * dp;
            let nav_w = 34.0 * dp;
            let done_r = Rect::new(br.x + br.w - done_w - 8.0 * dp, br.y + 8.0 * dp, done_w, 21.0 * dp);
            let mute_r = Rect::new(done_r.x - mute_w - 5.0 * dp, br.y + 8.0 * dp, mute_w, 21.0 * dp);
            let nav_r = Rect::new(mute_r.x - nav_w - 5.0 * dp, br.y + 8.0 * dp, nav_w, 21.0 * dp);
            ui_batch.rect(done_r, Rgba::hex(0xDC2626).with_alpha(0.92), 10.5 * dp);
            let dtw = renderer.measure("Done", 8.8 * dp, done_w - 4.0, Weight::Bold);
            renderer.text(gl, &mut ui_batch, "Done", done_r.x + (done_r.w - dtw) * 0.5, done_r.y + 13.8 * dp, 8.8 * dp, done_w - 4.0, Rgba::hex(0xFFFFFF), Weight::Bold);
            self.hits.push(HitBox { rect: done_r, action: Action::DeleteSavedTrip });

            let mlbl = if banner.muted { "Mute" } else { "Voice" };
            ui_batch.rect(mute_r, if banner.muted { pal.surface_2 } else { Rgba::hex(0x059669) }, 10.5 * dp);
            let mtw = renderer.measure(mlbl, 8.8 * dp, mute_w - 4.0, Weight::Bold);
            renderer.text(gl, &mut ui_batch, mlbl, mute_r.x + (mute_r.w - mtw) * 0.5, mute_r.y + 13.8 * dp, 8.8 * dp, mute_w - 4.0, Rgba::hex(0xFFFFFF), Weight::Bold);
            self.hits.push(HitBox { rect: mute_r, action: Action::ToggleGuideMute });

            ui_batch.rect(nav_r, Rgba::hex(0x2563EB), 10.5 * dp);
            let nvtw = renderer.measure("Nav", 8.8 * dp, nav_w - 4.0, Weight::Bold);
            renderer.text(gl, &mut ui_batch, "Nav", nav_r.x + (nav_r.w - nvtw) * 0.5, nav_r.y + 13.8 * dp, 8.8 * dp, nav_w - 4.0, Rgba::hex(0xFFFFFF), Weight::Bold);
            self.hits.push(HitBox { rect: nav_r, action: Action::EnterNavMode });

            // Bottom-right step controls (< / Next)
            let next_w = 38.0 * dp;
            let prev_w = 24.0 * dp;
            let next_r = Rect::new(br.x + br.w - next_w - 8.0 * dp, br.y + bh - 27.0 * dp, next_w, 20.0 * dp);
            let prev_r = Rect::new(next_r.x - prev_w - 4.0 * dp, br.y + bh - 27.0 * dp, prev_w, 20.0 * dp);
            let has_prev = banner.step_idx > 0;
            let has_next = banner.step_idx + 1 < banner.step_count;
            ui_batch.rect(prev_r, if has_prev { pal.surface_2 } else { pal.surface_2.with_alpha(0.45) }, 10.0 * dp);
            let ptw = renderer.measure("<", 9.5 * dp, prev_w - 4.0, Weight::Bold);
            renderer.text(gl, &mut ui_batch, "<", prev_r.x + (prev_r.w - ptw) * 0.5, prev_r.y + 13.5 * dp, 9.5 * dp, prev_w - 4.0, if has_prev { b_fg } else { pal.muted }, Weight::Bold);
            if has_prev {
                self.hits.push(HitBox { rect: prev_r, action: Action::GuidePrevStep });
            }
            ui_batch.rect(next_r, if has_next { Rgba::hex(0x2563EB) } else { pal.surface_2.with_alpha(0.45) }, 10.0 * dp);
            let ntw = renderer.measure("Next", 8.8 * dp, next_w - 4.0, Weight::Bold);
            renderer.text(gl, &mut ui_batch, "Next", next_r.x + (next_r.w - ntw) * 0.5, next_r.y + 13.5 * dp, 8.8 * dp, next_w - 4.0, if has_next { Rgba::hex(0xFFFFFF) } else { pal.muted }, Weight::Bold);
            if has_next {
                self.hits.push(HitBox { rect: next_r, action: Action::GuideNextStep });
            }

            // Text block: headline, live instruction, step sub-info
            let tx = ab.x + ab.w + 9.0 * dp;
            let top_w = (nav_r.x - tx - 6.0 * dp).max(66.0 * dp);
            let mid_w = (br.x + br.w - tx - 10.0 * dp).max(110.0 * dp);
            let sub_w = (prev_r.x - tx - 6.0 * dp).max(90.0 * dp);
            renderer.text(gl, &mut ui_batch, &banner.headline, tx, br.y + 21.5 * dp, 11.4 * dp, top_w, b_fg, Weight::Bold);
            renderer.text(gl, &mut ui_batch, &banner.instruction, tx, br.y + 39.0 * dp, 10.0 * dp, mid_w, b_fg, Weight::Regular);
            renderer.text(gl, &mut ui_batch, &banner.sub, tx, br.y + 60.5 * dp, 9.0 * dp, sub_w, b_sub, Weight::Regular);
        }

        // 6. Clean Chat-First Panel (Header + Active Filter Pills + Scrollable Chat Thread + Pinned Composer)
        ui_batch.rect(panel_rect, pal.bg, 0.0);

        let pad = if portrait { 14.0 * dp } else { 16.0 * dp };
        let inner_w = panel_rect.w - pad * 2.0;

        let header_h = if portrait { 70.0 * dp } else { 74.0 * dp };
        let bottom_pad = self.safe_bottom.max(self.keyboard_inset);
        let composer_h = (54.0 * dp) + bottom_pad;
        let chat_top = panel_rect.y + header_h;
        let chat_bottom = (panel_rect.y + panel_rect.h - composer_h).max(chat_top + 40.0 * dp);
        let chat_view_h = chat_bottom - chat_top;
        self.chat_rect = Rect::new(panel_rect.x, chat_top, panel_rect.w, chat_view_h);

        // --- 6a. Scrollable Chat Thread (strictly clipped to chat_top..chat_bottom!) ---
        let chat_mark = ui_batch.len();
        let draw_clipped_card = |batch: &mut Batch, r: Rect, rad: f32, fill: Rgba, border: Option<Rgba>, stroke: f32| {
            let vy0 = r.y.max(chat_top);
            let vy1 = (r.y + r.h).min(chat_bottom);
            if vy1 <= vy0 + 0.5 {
                return;
            }
            let vr = Rect::new(r.x, vy0, r.w, vy1 - vy0);
            let tr = if r.y < chat_top { 0.0 } else { rad.min(vr.h * 0.5) };
            let br = if r.y + r.h > chat_bottom { 0.0 } else { rad.min(vr.h * 0.5) };
            batch.rect_tb(vr, fill, tr, br);
            if let Some(bc) = border {
                if r.y >= chat_top - 0.5 && r.y + r.h <= chat_bottom + 0.5 {
                    batch.outline(vr, bc, rad, stroke);
                } else {
                    batch.line(vr.x, vr.y, vr.x, vr.y + vr.h, stroke, bc);
                    batch.line(vr.x + vr.w, vr.y, vr.x + vr.w, vr.y + vr.h, stroke, bc);
                    if r.y >= chat_top - 0.5 {
                        batch.line(vr.x, vr.y, vr.x + vr.w, vr.y, stroke, bc);
                    }
                    if r.y + r.h <= chat_bottom + 0.5 {
                        batch.line(vr.x, vr.y + vr.h, vr.x + vr.w, vr.y + vr.h, stroke, bc);
                    }
                }
            }
        };

        let mut cy = chat_top + 10.0 * dp - self.chat_scroll_y;
        let content_start_y = cy;
        let chat_len = self.chat.len();
        let last_route_idx = self.chat.iter().rposition(|m| m.route.is_some());

        for idx in 0..chat_len {
            let msg = self.chat[idx].clone();
            if msg.is_user {
                // Right-aligned user chat bubble
                let em = 11.8 * dp;
                let max_bw = inner_w * 0.78;
                let lines = wrap_lines(renderer, &msg.text, em, max_bw - 20.0 * dp, Weight::Regular);
                let mut widest = 0.0f32;
                for l in &lines {
                    widest = widest.max(renderer.measure(l, em, max_bw, Weight::Regular));
                }
                let bw = (widest + 22.0 * dp).min(max_bw).max(52.0 * dp);
                let line_h = 16.0 * dp;
                let bh = lines.len() as f32 * line_h + 14.0 * dp;
                let bx = panel_rect.x + panel_rect.w - pad - bw;
                if cy + bh > chat_top && cy < chat_bottom {
                    let r = Rect::new(bx, cy, bw, bh);
                    draw_clipped_card(&mut ui_batch, r, 13.0 * dp, pal.user_bubble, if dark { Some(pal.border) } else { None }, 1.0 * dp);
                    let txt_col = if dark { pal.text } else { Rgba::hex(0xFFFFFF) };
                    for (li, line) in lines.iter().enumerate() {
                        renderer.text(gl, &mut ui_batch, line, r.x + 11.0 * dp, r.y + 18.0 * dp + li as f32 * line_h, em, bw - 18.0 * dp, txt_col, Weight::Regular);
                    }
                }
                cy += bh + 9.0 * dp;
            } else {
                // Left-aligned AI assistant bubble (with optional inline Route Cards + Timeline!)
                let em = 11.5 * dp;
                let text_w = inner_w - 22.0 * dp;
                let lines = wrap_lines(renderer, &msg.text, em, text_w, Weight::Regular);
                let line_h = 15.8 * dp;
                let has_meta = !msg.meta.is_empty();
                let is_active_route_msg = last_route_idx == Some(idx) && msg.route.as_ref().is_some_and(|r| r.status == "ok" && !r.options.is_empty());

                // Pre-calculate full bubble height
                let mut bh = 14.0 * dp + lines.len() as f32 * line_h;
                if has_meta {
                    bh += 16.0 * dp;
                }
                let mut opt_card_h = 0.0f32;
                let mut timeline_h = 0.0f32;
                if is_active_route_msg {
                    if let Some(res) = &msg.route {
                        opt_card_h = 46.0 * dp;
                        bh += opt_card_h + 10.0 * dp;
                        if let Some(opt) = res.options.get(self.selected_opt) {
                            if opt.walk_start.is_some() || opt.walk_end.is_some() {
                                timeline_h += 29.0 * dp; // 3-mode street access selector (Walk | Ride No Toll | Drive Toll)
                            }
                            if opt.walk_start.is_some() { timeline_h += 21.0 * dp; }
                            for (li, _) in opt.legs.iter().enumerate() {
                                timeline_h += 37.0 * dp;
                                if opt.transfers_detail.iter().any(|t| t.after_leg == li + 1) {
                                    timeline_h += 21.0 * dp;
                                }
                            }
                            if opt.walk_end.is_some() { timeline_h += 21.0 * dp; }
                            if let Some(note) = &opt.fare_note {
                                let n_lines = wrap_lines(renderer, note, 9.5 * dp, text_w - 14.0 * dp, Weight::Regular);
                                let is_sim_note = note.starts_with("Sim 2 Jan 2027") || note.starts_with("Tarif 2027");
                                if is_sim_note {
                                    timeline_h += n_lines.len() as f32 * 13.0 * dp + 14.0 * dp;
                                } else {
                                    timeline_h += n_lines.len() as f32 * 13.5 * dp + 6.0 * dp;
                                }
                            }
                            // Room for the "Save & Start Guidance (Voice)" / "Saved Trip Active • Delete" action bar
                            timeline_h += 38.0 * dp;
                            bh += timeline_h + 6.0 * dp;
                        }
                    }
                }

                if cy + bh > chat_top && cy < chat_bottom {
                    let card_r = Rect::new(panel_rect.x + pad, cy, inner_w, bh);
                    draw_clipped_card(&mut ui_batch, card_r, 13.0 * dp, pal.surface, Some(pal.border), 1.0 * dp);

                    let mut iy = card_r.y + 16.0 * dp;
                    for line in &lines {
                        renderer.text(gl, &mut ui_batch, line, card_r.x + 11.0 * dp, iy, em, text_w, pal.text, Weight::Regular);
                        iy += line_h;
                    }
                    if has_meta {
                        renderer.text(gl, &mut ui_batch, &msg.meta, card_r.x + 11.0 * dp, iy + 2.0 * dp, 9.8 * dp, text_w, pal.green_text, Weight::Regular);
                        iy += 16.0 * dp;
                    }

                    if is_active_route_msg {
                        if let Some(res) = &msg.route {
                            let n_opts = res.options.len().min(3);
                            let gap = 6.0 * dp;
                            let ow_card = (text_w - gap * (n_opts.saturating_sub(1)) as f32) / n_opts.max(1) as f32;
                            let opt_y = iy - 4.0 * dp;
                            for (oi, opt) in res.options.iter().take(3).enumerate() {
                                let r = Rect::new(card_r.x + 11.0 * dp + oi as f32 * (ow_card + gap), opt_y, ow_card, opt_card_h);
                                let sel = oi == self.selected_opt;
                                draw_clipped_card(
                                    &mut ui_batch,
                                    r,
                                    9.0 * dp,
                                    if sel { pal.surface_2 } else { pal.bg },
                                    Some(if sel { pal.border_strong } else { pal.border }),
                                    if sel { 1.6 * dp } else { 1.0 * dp },
                                );
                                let top_l = format!("Opt {}", opt.option);
                                let fare_s = fmt_rp(opt.est_fare_idr);
                                renderer.text(gl, &mut ui_batch, &top_l, r.x + 7.0 * dp, r.y + 16.0 * dp, 10.8 * dp, ow_card * 0.5, pal.text, Weight::Bold);
                                let fw = renderer.measure(&fare_s, 9.8 * dp, ow_card * 0.6, Weight::Bold);
                                renderer.text(gl, &mut ui_batch, &fare_s, r.x + ow_card - fw - 6.0 * dp, r.y + 16.0 * dp, 9.8 * dp, ow_card * 0.6, pal.green_text, Weight::Bold);
                                let legs_s = opt.legs.iter().map(|l| l.route.as_str()).collect::<Vec<_>>().join(" → ");
                                let sub_s = format!("{}m • {}", opt.est_total_min, legs_s);
                                renderer.text(gl, &mut ui_batch, &sub_s, r.x + 7.0 * dp, r.y + opt_card_h - 10.0 * dp, 9.5 * dp, ow_card - 12.0 * dp, pal.muted, Weight::Regular);
                                if r.y + r.h > chat_top && r.y < chat_bottom {
                                    self.hits.push(HitBox { rect: r, action: Action::SelectOption(oi) });
                                }
                            }
                            iy = opt_y + opt_card_h + 10.0 * dp;

                            if let Some(opt) = res.options.get(self.selected_opt) {
                                let tx0 = card_r.x + 11.0 * dp;
                                if opt.walk_start.is_some() || opt.walk_end.is_some() {
                                    // Determine which street access profile is currently active for this route
                                    let active_p = if self.filters.access_profile != AccessProfile::Auto {
                                        self.filters.access_profile
                                    } else {
                                        let m_str = opt
                                            .walk_start
                                            .as_ref()
                                            .map(|w| w.access_mode.as_str())
                                            .or_else(|| opt.walk_end.as_ref().map(|w| w.access_mode.as_str()))
                                            .unwrap_or("walk");
                                        match AccessProfile::from_str_lossy(m_str) {
                                            AccessProfile::Auto => AccessProfile::Walk,
                                            other => other,
                                        }
                                    };
                                    let mode_pills: [(&str, AccessProfile, Rgba); 3] = [
                                        ("Walk", AccessProfile::Walk, Rgba::hex(0x059669)),
                                        ("Ride · No Toll", AccessProfile::RideNoToll, Rgba::hex(0xD97706)),
                                        ("Drive · Toll", AccessProfile::DriveToll, Rgba::hex(0x0284C7)),
                                    ];
                                    let mgap = 5.0 * dp;
                                    let mw = (text_w - mgap * 2.0) / 3.0;
                                    let mh = 22.0 * dp;
                                    for (mi, (mlbl, mp, accent)) in mode_pills.into_iter().enumerate() {
                                        let mr = Rect::new(tx0 + mi as f32 * (mw + mgap), iy - 2.0 * dp, mw, mh);
                                        let is_sel = active_p == mp;
                                        let (mbg, mfg, mbd) = if is_sel {
                                            (accent, Rgba::hex(0xFFFFFF), accent)
                                        } else {
                                            (pal.surface_2, pal.muted, pal.border)
                                        };
                                        draw_clipped_card(&mut ui_batch, mr, 7.0 * dp, mbg, Some(mbd), 1.0 * dp);
                                        let disp = if is_sel { format!("✓ {mlbl}") } else { mlbl.to_string() };
                                        let tw = renderer.measure(&disp, 9.0 * dp, mw - 6.0 * dp, Weight::Bold);
                                        renderer.text(gl, &mut ui_batch, &disp, mr.x + (mw - tw) * 0.5, mr.y + 14.5 * dp, 9.0 * dp, mw - 6.0 * dp, mfg, Weight::Bold);
                                        if !is_sel && mr.y + mr.h > chat_top && mr.y < chat_bottom {
                                            self.hits.push(HitBox { rect: mr, action: Action::SetAccessProfile(mp) });
                                        }
                                    }
                                    iy += 29.0 * dp;
                                }
                                if let Some(ws) = &opt.walk_start {
                                    let is_amari = ws.label.contains("AMARI");
                                    let mode_p = AccessProfile::from_str_lossy(&ws.access_mode);
                                    let dot_c = match mode_p {
                                        AccessProfile::RideNoToll => Rgba::hex(0xF59E0B),
                                        AccessProfile::DriveToll => Rgba::hex(0x38BDF8),
                                        _ => if is_amari { Rgba::hex(0xF59E0B) } else { Rgba::hex(0x10B981) },
                                    };
                                    ui_batch.circle(tx0 + 5.0 * dp, iy + 7.0 * dp, 3.8 * dp, dot_c);
                                    let dist_s = if ws.walk_m >= 1000 {
                                        format!("{:.1} km", ws.walk_m as f64 / 1000.0)
                                    } else {
                                        format!("{} m", ws.walk_m)
                                    };
                                    let verb = match mode_p {
                                        AccessProfile::RideNoToll => "Ride (no toll)",
                                        AccessProfile::DriveToll => "Drive (toll)",
                                        _ => "Walk",
                                    };
                                    let txt = if is_amari {
                                        format!("{verb} {dist_s} (~{} min) → AMARI: {}", ws.walk_min, ws.stop_name)
                                    } else {
                                        format!("{verb} {dist_s} ({} min) → {} [{}]", ws.walk_min, ws.stop_name, ws.stop_type)
                                    };
                                    renderer.text(gl, &mut ui_batch, &txt, tx0 + 16.0 * dp, iy + 11.0 * dp, 10.4 * dp, text_w - 18.0 * dp, if is_amari { pal.amber_text } else { pal.muted }, if is_amari { Weight::Bold } else { Weight::Regular });
                                    iy += 21.0 * dp;
                                }
                                for (li, leg) in opt.legs.iter().enumerate() {
                                    let (r, g, b) = parse_hex_color(&leg.color, dark);
                                    let lc = Rgba([r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0]);
                                    ui_batch.circle(tx0 + 5.0 * dp, iy + 8.5 * dp, 4.5 * dp, lc);
                                    ui_batch.line(tx0 + 5.0 * dp, iy + 13.0 * dp, tx0 + 5.0 * dp, iy + 34.0 * dp, 2.0 * dp, lc);

                                    let bw = (renderer.measure(&leg.route, 9.8 * dp, 68.0 * dp, Weight::Bold) + 11.0 * dp).max(32.0 * dp);
                                    let br = Rect::new(tx0 + 16.0 * dp, iy, bw, 17.0 * dp);
                                    ui_batch.rect(br, lc, 4.5 * dp);
                                    let btw = renderer.measure(&leg.route, 9.8 * dp, bw - 4.0, Weight::Bold);
                                    renderer.text(gl, &mut ui_batch, &leg.route, br.x + (bw - btw) * 0.5, br.y + 12.2 * dp, 9.8 * dp, bw - 4.0, badge_text_color(r, g, b), Weight::Bold);

                                    let stops_hdr = format!("{} → {}", leg.board_stop, leg.alight_stop);
                                    renderer.text(gl, &mut ui_batch, &stops_hdr, br.x + bw + 7.0 * dp, iy + 12.2 * dp, 10.8 * dp, text_w - bw - 26.0 * dp, pal.text, Weight::Bold);
                                    let alt_hint = if !leg.alt_routes.is_empty() {
                                        format!("or {} • ", leg.alt_routes.join(", "))
                                    } else {
                                        String::new()
                                    };
                                    let seat_hint = if li >= 1 && leg.board_stop_seq > 0 && (self.filters.prefer_seat || leg.est_ride_min >= 25) && leg.board_stop_seq <= 3 {
                                        if leg.board_stop_seq == 1 {
                                            "Stop #1 (terminus) • ".to_string()
                                        } else {
                                            format!("Stop #{} (early board) • ", leg.board_stop_seq)
                                        }
                                    } else {
                                        String::new()
                                    };
                                    let meta = format!("{seat_hint}{alt_hint}{} • {} stops (~{} min) • arah {}", leg.category, leg.num_stops, leg.est_ride_min, leg.headsign);
                                    renderer.text(gl, &mut ui_batch, &meta, tx0 + 16.0 * dp, iy + 28.0 * dp, 9.8 * dp, text_w - 18.0 * dp, pal.muted, Weight::Regular);
                                    iy += 37.0 * dp;

                                    if let Some(td) = opt.transfers_detail.iter().find(|t| t.after_leg == li + 1) {
                                        if td.transfer_type == "waypoint" {
                                            ui_batch.circle(tx0 + 5.0 * dp, iy + 7.0 * dp, 4.2 * dp, Rgba::hex(0x38BDF8));
                                            let t_txt = format!("Stopover: {} ({})", td.from_stop, td.tap_note);
                                            renderer.text(gl, &mut ui_batch, &t_txt, tx0 + 16.0 * dp, iy + 11.0 * dp, 10.4 * dp, text_w - 18.0 * dp, Rgba::hex(0x38BDF8), Weight::Bold);
                                        } else {
                                            ui_batch.circle(tx0 + 5.0 * dp, iy + 7.0 * dp, 3.4 * dp, Rgba::hex(0xF59E0B));
                                            let t_txt = if td.walk_m > 0 {
                                                format!("Walk {} m ({} min, {}) → {}", td.walk_m, td.walk_min, td.tap_note, td.to_stop)
                                            } else {
                                                format!("Transfer at {} ({})", td.to_stop, td.tap_note)
                                            };
                                            renderer.text(gl, &mut ui_batch, &t_txt, tx0 + 16.0 * dp, iy + 11.0 * dp, 10.0 * dp, text_w - 18.0 * dp, pal.muted, Weight::Regular);
                                        }
                                        iy += 21.0 * dp;
                                    }
                                }
                                if let Some(we) = &opt.walk_end {
                                    let is_amari = we.label.contains("AMARI");
                                    let mode_p = AccessProfile::from_str_lossy(&we.access_mode);
                                    let dot_c = match mode_p {
                                        AccessProfile::RideNoToll => Rgba::hex(0xF59E0B),
                                        AccessProfile::DriveToll => Rgba::hex(0x38BDF8),
                                        _ => if is_amari { Rgba::hex(0xF59E0B) } else { Rgba::hex(0xEF4444) },
                                    };
                                    ui_batch.circle(tx0 + 5.0 * dp, iy + 7.0 * dp, 3.8 * dp, dot_c);
                                    let dist_s = if we.walk_m >= 1000 {
                                        format!("{:.1} km", we.walk_m as f64 / 1000.0)
                                    } else {
                                        format!("{} m", we.walk_m)
                                    };
                                    let verb = match mode_p {
                                        AccessProfile::RideNoToll => "Ride (no toll)",
                                        AccessProfile::DriveToll => "Drive (toll)",
                                        _ => "Walk",
                                    };
                                    let txt = if is_amari {
                                        format!("{verb} {dist_s} (~{} min) from AMARI {} → {}", we.walk_min, we.stop_name, res.destination)
                                    } else {
                                        format!("{verb} {dist_s} ({} min) → {}", we.walk_min, res.destination)
                                    };
                                    renderer.text(gl, &mut ui_batch, &txt, tx0 + 16.0 * dp, iy + 11.0 * dp, 10.4 * dp, text_w - 18.0 * dp, if is_amari { pal.amber_text } else { pal.text }, if is_amari { Weight::Bold } else { Weight::Regular });
                                    iy += 21.0 * dp;
                                }
                                if let Some(note) = &opt.fare_note {
                                    let n_lines = wrap_lines(renderer, note, 9.5 * dp, text_w - 14.0 * dp, Weight::Regular);
                                    let is_sim_note = note.starts_with("Sim 2 Jan 2027") || note.starts_with("Tarif 2027");
                                    if is_sim_note {
                                        let box_h = n_lines.len() as f32 * 13.0 * dp + 10.0 * dp;
                                        let nr = Rect::new(tx0, iy, text_w, box_h);
                                        let is_saving = note.contains("Hemat ") || note.contains("Sama ");
                                        let (nbg, nfg, nbd) = if is_saving {
                                            (pal.green_bg, pal.green_text, Rgba::hex(0x059669).with_alpha(0.45))
                                        } else {
                                            (pal.amber_bg, pal.amber_text, Rgba::hex(0xD97706).with_alpha(0.55))
                                        };
                                        draw_clipped_card(&mut ui_batch, nr, 8.0 * dp, nbg, Some(nbd), 1.0 * dp);
                                        let mut ny = nr.y + 13.0 * dp;
                                        for nl in &n_lines {
                                            renderer.text(gl, &mut ui_batch, nl, nr.x + 7.0 * dp, ny, 9.5 * dp, text_w - 14.0 * dp, nfg, Weight::Bold);
                                            ny += 13.0 * dp;
                                        }
                                        iy += box_h + 4.0 * dp;
                                    } else {
                                        for nl in &n_lines {
                                            renderer.text(gl, &mut ui_batch, nl, tx0, iy + 10.0 * dp, 9.5 * dp, text_w, pal.green_text, Weight::Regular);
                                            iy += 13.5 * dp;
                                        }
                                        iy += 6.0 * dp;
                                    }
                                }
                                // Prominent Save & Start Voice Guidance / Delete Saved Trip bar
                                let btn_y = iy + 6.0 * dp;
                                let btn_h = 30.0 * dp;
                                if self.is_current_route_saved() {
                                    let del_w = 64.0 * dp;
                                    let nav_btn_w = 78.0 * dp;
                                    let st_w = (text_w - del_w - nav_btn_w - 12.0 * dp).max(80.0 * dp);
                                    let st_r = Rect::new(tx0, btn_y, st_w, btn_h);
                                    let nav_r = Rect::new(st_r.x + st_w + 6.0 * dp, btn_y, nav_btn_w, btn_h);
                                    let del_r = Rect::new(nav_r.x + nav_btn_w + 6.0 * dp, btn_y, del_w, btn_h);
                                    draw_clipped_card(&mut ui_batch, st_r, 9.0 * dp, pal.green_bg, Some(Rgba::hex(0x059669)), 1.0 * dp);
                                    let step_info = self
                                        .saved_trip
                                        .as_ref()
                                        .map(|g| format!("Saved • Step {}/{}", g.state.current_step + 1, g.steps.len().max(1)))
                                        .unwrap_or_else(|| "Saved Trip".to_string());
                                    let stw = renderer.measure(&step_info, 10.0 * dp, st_r.w - 8.0 * dp, Weight::Bold);
                                    renderer.text(gl, &mut ui_batch, &step_info, st_r.x + (st_r.w - stw) * 0.5, st_r.y + 19.2 * dp, 10.0 * dp, st_r.w - 8.0 * dp, pal.green_text, Weight::Bold);
                                    if st_r.y + st_r.h > chat_top && st_r.y < chat_bottom {
                                        self.hits.push(HitBox { rect: st_r, action: Action::EnterNavMode });
                                    }

                                    draw_clipped_card(&mut ui_batch, nav_r, 9.0 * dp, Rgba::hex(0x2563EB), None, 0.0);
                                    let ntw = renderer.measure("Nav Map", 10.0 * dp, nav_btn_w - 6.0 * dp, Weight::Bold);
                                    renderer.text(gl, &mut ui_batch, "Nav Map", nav_r.x + (nav_r.w - ntw) * 0.5, nav_r.y + 19.2 * dp, 10.0 * dp, nav_btn_w - 6.0 * dp, Rgba::hex(0xFFFFFF), Weight::Bold);
                                    if nav_r.y + nav_r.h > chat_top && nav_r.y < chat_bottom {
                                        self.hits.push(HitBox { rect: nav_r, action: Action::EnterNavMode });
                                    }

                                    draw_clipped_card(&mut ui_batch, del_r, 9.0 * dp, Rgba::hex(0xDC2626), None, 0.0);
                                    let dtw = renderer.measure("Delete", 10.0 * dp, del_w - 6.0 * dp, Weight::Bold);
                                    renderer.text(gl, &mut ui_batch, "Delete", del_r.x + (del_r.w - dtw) * 0.5, del_r.y + 19.2 * dp, 10.0 * dp, del_w - 6.0 * dp, Rgba::hex(0xFFFFFF), Weight::Bold);
                                    if del_r.y + del_r.h > chat_top && del_r.y < chat_bottom {
                                        self.hits.push(HitBox { rect: del_r, action: Action::DeleteSavedTrip });
                                    }
                                } else {
                                    let save_r = Rect::new(tx0, btn_y, text_w, btn_h);
                                    draw_clipped_card(&mut ui_batch, save_r, 9.0 * dp, Rgba::hex(0x2563EB), None, 0.0);
                                    let slbl = "Save Route & Start Voice Guidance";
                                    let stw = renderer.measure(slbl, 10.6 * dp, text_w - 12.0 * dp, Weight::Bold);
                                    renderer.text(gl, &mut ui_batch, slbl, save_r.x + (save_r.w - stw) * 0.5, save_r.y + 19.5 * dp, 10.6 * dp, text_w - 12.0 * dp, Rgba::hex(0xFFFFFF), Weight::Bold);
                                    if save_r.y + save_r.h > chat_top && save_r.y < chat_bottom {
                                        self.hits.push(HitBox { rect: save_r, action: Action::SaveAndGuide });
                                    }
                                }
                            }
                        }
                    }
                }
                cy += bh + 10.0 * dp;
            }
        }

        // Live "Thinking..." AI bubble while Qwen3.5-0.8B is running
        if self.ai_thinking {
            let bh = 34.0 * dp;
            if cy + bh > chat_top && cy < chat_bottom {
                let r = Rect::new(panel_rect.x + pad, cy, 176.0 * dp, bh);
                draw_clipped_card(&mut ui_batch, r, 12.0 * dp, pal.amber_bg, None, 0.0);
                renderer.text(gl, &mut ui_batch, "Qwen3.5-0.8B thinking…", r.x + 12.0 * dp, r.y + 21.0 * dp, 10.8 * dp, r.w - 16.0 * dp, pal.amber_text, Weight::Bold);
            }
            cy += bh + 10.0 * dp;
        }

        // Pixel-exact vertical clipping for all chat glyphs, dots, badges, and lines!
        ui_batch.clip_y(chat_mark, chat_top, chat_bottom);

        let total_content_h = (cy - content_start_y) + 12.0 * dp;
        self.chat_max_scroll = (total_content_h - chat_view_h).max(0.0);
        if self.chat_auto_bottom {
            self.chat_scroll_y = self.chat_max_scroll;
        } else {
            self.chat_scroll_y = self.chat_scroll_y.clamp(0.0, self.chat_max_scroll);
        }

        // --- 6b. Opaque Panel Header + Active Stateful Filter Pills (clips scrolled chat top!) ---
        let hdr_rect = Rect::new(panel_rect.x, panel_rect.y, panel_rect.w, header_h);
        ui_batch.rect(hdr_rect, pal.bg, 0.0);
        if portrait {
            ui_batch.line(panel_rect.x, panel_rect.y, panel_rect.x + panel_rect.w, panel_rect.y, 1.0 * dp, pal.border);
        } else {
            ui_batch.line(panel_rect.x + panel_rect.w, panel_rect.y, panel_rect.x + panel_rect.w, panel_rect.y + panel_rect.h, 1.0 * dp, pal.border);
        }
        ui_batch.line(panel_rect.x, chat_top, panel_rect.x + panel_rect.w, chat_top, 1.0 * dp, pal.border);

        let hy = panel_rect.y + 10.0 * dp;

        let show_dl_badge = self.model_download_dir.is_some()
            && !self.model_downloading
            && self.ai_badge == "Local Router";
        let badge_owned: String;
        let badge_txt = if self.model_downloading {
            let pct = ((self.model_dl_bytes as f64 / self.model_dl_total.max(1) as f64) * 100.0).clamp(0.0, 100.0);
            badge_owned = format!("↓ AI {pct:.0}%");
            badge_owned.as_str()
        } else if show_dl_badge {
            "↓ Download AI"
        } else if self.ai_thinking {
            "Qwen3.5-0.8B • Thinking…"
        } else {
            self.ai_badge.as_str()
        };
        let badge_w = (renderer.measure(badge_txt, 9.8 * dp, 172.0 * dp, Weight::Bold) + 16.0 * dp).clamp(108.0 * dp, 176.0 * dp);
        let tag_r = Rect::new(panel_rect.x + pad, hy, badge_w, 21.0 * dp);
        let (tag_bg, tag_fg) = if self.model_downloading || self.ai_thinking || self.ai_badge.contains("Loading") {
            (pal.amber_bg, pal.amber_text)
        } else if show_dl_badge {
            (Rgba::hex(0x2563EB), Rgba::hex(0xFFFFFF))
        } else {
            (pal.green_bg, pal.green_text)
        };
        ui_batch.rect(tag_r, tag_bg, 10.5 * dp);
        let tw = renderer.measure(badge_txt, 9.8 * dp, badge_w - 8.0 * dp, Weight::Bold);
        renderer.text(gl, &mut ui_batch, badge_txt, tag_r.x + (tag_r.w - tw) * 0.5, tag_r.y + 14.2 * dp, 9.8 * dp, badge_w - 8.0 * dp, tag_fg, Weight::Bold);
        if show_dl_badge {
            self.hits.push(HitBox { rect: tag_r, action: Action::StartModelDownload });
        } else if self.model_download_dir.is_some() {
            self.hits.push(HitBox { rect: tag_r, action: Action::ToggleDbModal });
        }

        // Compact "Clear" button right-aligned whenever there is chat history or a route
        if !self.ai_thinking && (self.chat.len() > 1 || self.current_route.is_some()) {
            let clr_lbl = "Clear";
            let clr_w = (renderer.measure(clr_lbl, 9.8 * dp, 56.0 * dp, Weight::Bold) + 16.0 * dp).clamp(44.0 * dp, 58.0 * dp);
            let clr_r = Rect::new(panel_rect.x + panel_rect.w - pad - clr_w, hy, clr_w, 21.0 * dp);
            ui_batch.rect(clr_r, pal.surface_2, 10.5 * dp);
            ui_batch.outline(clr_r, pal.border, 10.5 * dp, 1.0 * dp);
            let ctw = renderer.measure(clr_lbl, 9.8 * dp, clr_w - 6.0 * dp, Weight::Bold);
            renderer.text(gl, &mut ui_batch, clr_lbl, clr_r.x + (clr_r.w - ctw) * 0.5, clr_r.y + 14.2 * dp, 9.8 * dp, clr_w - 6.0 * dp, pal.text, Weight::Bold);
            self.hits.push(HitBox { rect: clr_r, action: Action::ClearChat });
        }

        // Stateful Filter Pills Row with unmistakable ACTIVE highlight & disabled state before a route exists!
        let has_route = self.has_active_route();
        let alt_lbl = if self.filters.alt_step > 0 && has_route {
            format!("✓ Alt #{}", self.filters.alt_step + 1)
        } else {
            "Other".to_string()
        };
        let cheap_lbl = if self.filters.cheaper { "✓ Cheap" } else { "Cheaper" };
        let bus_lbl = if self.filters.bus_only { "✓ Bus" } else { "Bus Only" };
        let seat_lbl = if self.filters.prefer_seat { "✓ Seat" } else { "Seat" };
        let rev_lbl = if self.filters.reversed && has_route { "⇄ Rev" } else { "Reverse" };

        let pills: [(&str, bool, bool, Action); 5] = [
            (alt_lbl.as_str(), self.filters.alt_step > 0 && has_route, has_route, Action::ToggleOther),
            (cheap_lbl, self.filters.cheaper, true, Action::ToggleCheaper),
            (bus_lbl, self.filters.bus_only, true, Action::ToggleBusOnly),
            (seat_lbl, self.filters.prefer_seat, true, Action::ToggleSeatFirst),
            (rev_lbl, self.filters.reversed && has_route, has_route, Action::ToggleReverse),
        ];
        let py = hy + 26.0 * dp;
        let ph = 26.0 * dp;
        let pgap = 5.0 * dp;
        let mw = (inner_w - pgap * 4.0) / 5.0;
        let dim_fg = Rgba([pal.muted.0[0], pal.muted.0[1], pal.muted.0[2], 0.42]);
        let dim_border = Rgba([pal.border.0[0], pal.border.0[1], pal.border.0[2], 0.45]);
        for (i, (lbl, is_active, enabled, act)) in pills.into_iter().enumerate() {
            let r = Rect::new(panel_rect.x + pad + i as f32 * (mw + pgap), py, mw, ph);
            let (bg, fg, border_c) = if !enabled {
                (pal.bg, dim_fg, dim_border)
            } else if is_active {
                (pal.btn_bg, pal.btn_text, pal.btn_bg)
            } else {
                (pal.surface_2, pal.text, pal.border)
            };
            ui_batch.rect(r, bg, 13.0 * dp);
            ui_batch.outline(r, border_c, 13.0 * dp, if is_active { 1.4 * dp } else { 1.0 * dp });
            let tw = renderer.measure(lbl, 9.4 * dp, mw - 4.0, Weight::Bold);
            renderer.text(gl, &mut ui_batch, lbl, r.x + (mw - tw) * 0.5, r.y + ph * 0.66, 9.4 * dp, mw - 4.0, fg, Weight::Bold);
            if enabled {
                self.hits.push(HitBox { rect: r, action: act });
            }
        }

        // --- 6c. Pinned Bottom Chat Composer (clips scrolled chat bottom!) ---
        let comp_rect = Rect::new(panel_rect.x, chat_bottom, panel_rect.w, panel_rect.y + panel_rect.h - chat_bottom);
        ui_batch.rect(comp_rect, pal.bg, 0.0);
        ui_batch.line(panel_rect.x, chat_bottom, panel_rect.x + panel_rect.w, chat_bottom, 1.0 * dp, pal.border);

        if !self.native_composer {
            let inp_h = 36.0 * dp;
            let inp_r = Rect::new(panel_rect.x + pad, chat_bottom + 9.0 * dp, inner_w, inp_h);
            ui_batch.rect(inp_r, pal.surface_2, 18.0 * dp);
            ui_batch.outline(inp_r, if self.input_focused { pal.border_strong } else { pal.border }, 18.0 * dp, if self.input_focused { 1.5 * dp } else { 1.0 * dp });
            let disp = if self.input_text.is_empty() {
                "Ask AI (e.g. dari Halte Layur ke PIK 2)..."
            } else {
                &self.input_text
            };
            let disp_col = if self.input_text.is_empty() { pal.muted } else { pal.text };
            renderer.text(gl, &mut ui_batch, disp, inp_r.x + 14.0 * dp, inp_r.y + inp_h * 0.63, 11.5 * dp, inp_r.w - 66.0 * dp, disp_col, Weight::Regular);
            let go_r = Rect::new(inp_r.x + inp_r.w - 50.0 * dp, inp_r.y + 4.0 * dp, 44.0 * dp, inp_h - 8.0 * dp);
            ui_batch.rect(go_r, pal.btn_bg, 14.0 * dp);
            let gw = renderer.measure("Send", 10.6 * dp, 40.0 * dp, Weight::Bold);
            renderer.text(gl, &mut ui_batch, "Send", go_r.x + (go_r.w - gw) * 0.5, go_r.y + go_r.h * 0.67, 10.6 * dp, 40.0 * dp, pal.btn_text, Weight::Bold);
            self.hits.push(HitBox { rect: inp_r, action: Action::FocusInput });
            self.hits.push(HitBox { rect: go_r, action: Action::SubmitInput });
        }

        // --- 7. Optional Offline DB & Auto-Update Interval Modal ---
        if self.db_modal_open {
            self.hits.clear();
            ui_batch.rect(Rect::new(0.0, 0.0, sw, sh), Rgba::hex(0x000000).with_alpha(if dark { 0.68 } else { 0.42 }), 0.0);

            let mw = (sw - 28.0 * dp).min(380.0 * dp);
            let show_ai_sec = self.model_download_dir.is_some();
            let mh = if show_ai_sec { 386.0 * dp } else { 264.0 * dp };
            let mx = (sw - mw) * 0.5;
            let my = (self.safe_top + 48.0 * dp).min((sh - mh - 80.0 * dp).max(self.safe_top + 12.0 * dp));
            let mr = Rect::new(mx, my, mw, mh);

            ui_batch.rect(mr, pal.surface, 16.0 * dp);
            ui_batch.outline(mr, pal.border_strong.with_alpha(0.35), 16.0 * dp, 1.2 * dp);
            // Swallow taps inside the modal card so backdrop taps close it cleanly
            self.hits.push(HitBox { rect: mr, action: Action::SetDbInterval(self.db_prefs.interval_hours) });

            let pad_m = 16.0 * dp;
            let in_w = mw - pad_m * 2.0;

            // Header + Close button
            renderer.text(gl, &mut ui_batch, "Transit Database", mx + pad_m, my + 28.0 * dp, 15.0 * dp, in_w - 36.0 * dp, pal.text, Weight::Bold);
            let close_r = Rect::new(mx + mw - pad_m - 26.0 * dp, my + 12.0 * dp, 26.0 * dp, 26.0 * dp);
            ui_batch.rect(close_r, pal.surface_2, 13.0 * dp);
            ui_batch.outline(close_r, pal.border, 13.0 * dp, 1.0 * dp);
            let xtw = renderer.measure("X", 11.0 * dp, 22.0 * dp, Weight::Bold);
            renderer.text(gl, &mut ui_batch, "X", close_r.x + (close_r.w - xtw) * 0.5, close_r.y + 17.2 * dp, 11.0 * dp, 22.0 * dp, pal.text, Weight::Bold);
            self.hits.push(HitBox { rect: close_r, action: Action::CloseDbModal });

            // Local DB stats & build info
            let (stops_n, routes_n) = self.router.stats();
            let built = if self.db_prefs.installed_built_at.is_empty() {
                "Bundled".to_string()
            } else {
                self.db_prefs.installed_built_at.replace('T', " ").replace('Z', " UTC")
            };
            let stats_line = if self.router.gazetteer_count >= 1000 {
                format!("{stops_n} stops • {routes_n} routes • {}k POIs", self.router.gazetteer_count / 1000)
            } else {
                format!("{stops_n} stops • {routes_n} routes • Auto: {}", interval_label(self.db_prefs.interval_hours))
            };
            let built_line = format!("Built: {built}  •  Checked: {}", format_age(self.db_prefs.last_check_epoch));
            renderer.text(gl, &mut ui_batch, &stats_line, mx + pad_m, my + 52.0 * dp, 11.2 * dp, in_w, pal.text, Weight::Regular);
            renderer.text(gl, &mut ui_batch, &built_line, mx + pad_m, my + 70.0 * dp, 10.0 * dp, in_w, pal.muted, Weight::Regular);

            // Live status pill
            let st_r = Rect::new(mx + pad_m, my + 82.0 * dp, in_w, 30.0 * dp);
            let (st_bg, st_fg) = if self.db_checking {
                (pal.amber_bg, pal.amber_text)
            } else if self.db_status_msg.contains("Updated") || self.db_status_msg.contains("up to date") {
                (pal.green_bg, pal.green_text)
            } else {
                (pal.surface_2, pal.muted)
            };
            ui_batch.rect(st_r, st_bg, 9.0 * dp);
            renderer.text(gl, &mut ui_batch, &self.db_status_msg, st_r.x + 10.0 * dp, st_r.y + 19.2 * dp, 10.6 * dp, in_w - 20.0 * dp, st_fg, Weight::Bold);

            // Auto-update interval pills (Off, 6h, 12h, 24h, 7d)
            renderer.text(gl, &mut ui_batch, "Auto-update interval (no app update needed):", mx + pad_m, my + 132.0 * dp, 10.6 * dp, in_w, pal.muted, Weight::Bold);
            let gap_i = 6.0 * dp;
            let n_int = INTERVAL_OPTIONS.len() as f32;
            let iw = (in_w - gap_i * (n_int - 1.0)) / n_int;
            let iy = my + 142.0 * dp;
            let ih = 32.0 * dp;
            for (idx_i, &(hrs, lbl)) in INTERVAL_OPTIONS.iter().enumerate() {
                let ir = Rect::new(mx + pad_m + idx_i as f32 * (iw + gap_i), iy, iw, ih);
                let active = self.db_prefs.interval_hours == hrs;
                ui_batch.rect(ir, if active { pal.btn_bg } else { pal.surface_2 }, 10.0 * dp);
                ui_batch.outline(ir, if active { pal.btn_bg } else { pal.border }, 10.0 * dp, if active { 1.4 * dp } else { 1.0 * dp });
                let ltw = renderer.measure(lbl, 11.0 * dp, iw - 4.0, Weight::Bold);
                renderer.text(gl, &mut ui_batch, lbl, ir.x + (iw - ltw) * 0.5, ir.y + 20.5 * dp, 11.0 * dp, iw - 4.0, if active { pal.btn_text } else { pal.text }, Weight::Bold);
                self.hits.push(HitBox { rect: ir, action: Action::SetDbInterval(hrs) });
            }

            // Primary "Check & Update Now" button
            let upd_r = Rect::new(mx + pad_m, my + 188.0 * dp, in_w, 38.0 * dp);
            let upd_bg = if self.db_checking { Rgba::hex(0xD97706) } else { Rgba::hex(0x2563EB) };
            ui_batch.rect(upd_r, upd_bg, 11.0 * dp);
            let upd_lbl = if self.db_checking { "Updating database…" } else { "Check & Update Now" };
            let utw = renderer.measure(upd_lbl, 12.0 * dp, in_w - 16.0 * dp, Weight::Bold);
            renderer.text(gl, &mut ui_batch, upd_lbl, upd_r.x + (in_w - utw) * 0.5, upd_r.y + 23.5 * dp, 12.0 * dp, in_w - 16.0 * dp, Rgba::hex(0xFFFFFF), Weight::Bold);
            if !self.db_checking {
                self.hits.push(HitBox { rect: upd_r, action: Action::CheckDbUpdateNow });
            }

            // Footer note
            renderer.text(
                gl,
                &mut ui_batch,
                "GitHub Actions rebuilds GTFS every 6h • OTA ~3 MB gzipped",
                mx + pad_m,
                my + 246.0 * dp,
                9.5 * dp,
                in_w,
                pal.muted,
                Weight::Regular,
            );

            // Optional On-Device AI Model Downloader section (Android)
            if show_ai_sec {
                let sep_y = my + 260.0 * dp;
                ui_batch.line(mx + pad_m, sep_y, mx + mw - pad_m, sep_y, 1.0 * dp, pal.border);
                renderer.text(gl, &mut ui_batch, "On-Device AI Model (Qwen3.5-0.8B v4)", mx + pad_m, sep_y + 20.0 * dp, 12.2 * dp, in_w, pal.text, Weight::Bold);

                // AI status + progress bar
                let ast_r = Rect::new(mx + pad_m, sep_y + 28.0 * dp, in_w, 28.0 * dp);
                let ai_loaded = self.ai_badge.starts_with("Qwen3.5");
                let (ast_bg, ast_fg) = if self.model_downloading {
                    (pal.amber_bg, pal.amber_text)
                } else if ai_loaded {
                    (pal.green_bg, pal.green_text)
                } else {
                    (pal.surface_2, pal.muted)
                };
                ui_batch.rect(ast_r, ast_bg, 8.0 * dp);
                if self.model_downloading && self.model_dl_total > 0 {
                    let frac = (self.model_dl_bytes as f32 / self.model_dl_total as f32).clamp(0.0, 1.0);
                    if frac > 0.01 {
                        let fill_r = Rect::new(ast_r.x, ast_r.y, ast_r.w * frac, ast_r.h);
                        ui_batch.rect(fill_r, Rgba::hex(0xF59E0B).with_alpha(0.28), 8.0 * dp);
                    }
                }
                let status_line = if !self.model_downloading
                    && ai_loaded
                    && !self.ai_badge.contains("Loading")
                    && !self.ai_badge.contains("Updating")
                    && (self.model_dl_status.starts_with("Downloaded")
                        || self.model_dl_status.starts_with("Updated LoRA")
                        || self.model_dl_status.starts_with("Not installed"))
                {
                    format!("Active: {}", self.ai_badge)
                } else {
                    self.model_dl_status.clone()
                };
                renderer.text(gl, &mut ui_batch, &status_line, ast_r.x + 10.0 * dp, ast_r.y + 18.2 * dp, 10.2 * dp, in_w - 20.0 * dp, ast_fg, Weight::Bold);

                // Download / Check Incremental Update / Cancel button
                let modular_ready = self
                    .model_download_dir
                    .as_deref()
                    .is_some_and(has_modular_ai_installed);
                let mdl_r = Rect::new(mx + pad_m, sep_y + 64.0 * dp, in_w, 38.0 * dp);
                let (mdl_bg, mdl_fg, mdl_lbl, mdl_act) = if self.model_downloading {
                    (Rgba::hex(0xDC2626), Rgba::hex(0xFFFFFF), "Cancel AI Download", Action::CancelModelDownload)
                } else if modular_ready {
                    (Rgba::hex(0x2563EB), Rgba::hex(0xFFFFFF), "Check AI Update (~19 MB LoRA)", Action::StartModelDownload)
                } else if ai_loaded {
                    (pal.surface_2, pal.text, "Switch to Modular AI (Base + LoRA)", Action::StartModelDownload)
                } else {
                    (Rgba::hex(0x059669), Rgba::hex(0xFFFFFF), "Download AI Model (Base + LoRA)", Action::StartModelDownload)
                };
                ui_batch.rect(mdl_r, mdl_bg, 11.0 * dp);
                if !self.model_downloading && !modular_ready && ai_loaded {
                    ui_batch.outline(mdl_r, pal.border, 11.0 * dp, 1.0 * dp);
                }
                let mtw = renderer.measure(mdl_lbl, 11.8 * dp, in_w - 16.0 * dp, Weight::Bold);
                renderer.text(gl, &mut ui_batch, mdl_lbl, mdl_r.x + (in_w - mtw) * 0.5, mdl_r.y + 23.2 * dp, 11.8 * dp, in_w - 16.0 * dp, mdl_fg, Weight::Bold);
                self.hits.push(HitBox { rect: mdl_r, action: mdl_act });

                renderer.text(
                    gl,
                    &mut ui_batch,
                    "Base downloaded once • Future updates only ~19 MB LoRA",
                    mx + pad_m,
                    sep_y + 116.0 * dp,
                    9.3 * dp,
                    in_w,
                    pal.muted,
                    Weight::Regular,
                );
            }
        }

        renderer.draw_layer(gl, &ui_batch, (screen.0 as i32, screen.1 as i32), false);
    }
}

impl Drop for JakApp {
    fn drop(&mut self) {
        let (lock, cv) = &*self.tile_queue;
        if let Ok(mut q) = lock.lock() {
            q.shutdown = true;
            cv.notify_all();
        }
        let (nlock, ncv) = &*self.nav_queue;
        if let Ok(mut q) = nlock.lock() {
            q.shutdown = true;
            ncv.notify_all();
        }
    }
}
