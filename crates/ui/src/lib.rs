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

use guidance::{
    delete_trip_state, load_trip_state, save_trip_state, SavedTripGuidance,
};
use holo_glass_draw::batch::Batch;
use holo_glass_draw::glass::Live;
use holo_glass_draw::{Rect, Rgba};
use holo_glass_platform::fonts::Weight;
use holo_glass_platform::gpu::{self, Gl, PageDraw, PageTile};
use holo_glass_platform::render::Renderer;
use jak_llm::{AssistantTurn, LocalAssistant, RouteFilters};
use jak_map::{
    lat_to_world_y, lon_to_world_x, parse_hex_color, rasterize_route_overlay, MapEngine, MapTheme,
    PlaceLabel, RasterTile, TileKey,
};
use jak_router::{RouteResponse, TransitRouter};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const MAX_CACHED_TILES: usize = 96;
const MIN_ZOOM: f64 = 9.4;
const MAX_ZOOM: f64 = 18.5;

fn tile_px_for_zoom(z: u8) -> u32 {
    if z >= 14 { 768 } else if z == 13 { 512 } else { 384 }
}

#[derive(Clone, Debug)]
pub enum Action {
    ToggleTheme,
    ZoomIn,
    ZoomOut,
    FitRoute,
    CenterGps,
    SaveAndGuide,
    GuidePrevStep,
    GuideNextStep,
    ToggleGuideMute,
    DeleteSavedTrip,
    ToggleOther,
    ToggleCheaper,
    ToggleBusOnly,
    ToggleReverse,
    ClearChat,
    SelectOption(usize),
    FocusInput,
    SubmitInput,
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
    Query(String),
    ApplyFilters { filters: RouteFilters, label: String },
    SyncFilters(RouteFilters),
    SetGpsOrigin(String),
    RestoreRoute(RouteResponse),
    ClearChat,
}

enum AiResp {
    EngineStatus(String),
    Turn(AssistantTurn),
}

struct TileQueue {
    stack: Vec<TileKey>, // LIFO so newest zoom level rasterizes first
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
    saved_trip: Option<SavedTripGuidance>,
    speech_queue: VecDeque<(String, bool)>,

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
        let router = TransitRouter::open(&db_path)?;
        let map_engine = Arc::new(MapEngine::open(&pmtiles_path)?);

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

        // 2. Spawn dedicated background AI worker (eagerly loads Qwen3.5-0.8B GGUF off-thread!)
        let has_gguf = model_path.as_ref().is_some_and(|p| p.is_file());
        let init_badge = if has_gguf && jak_llm::llama_ffi::EmbeddedLlm::compiled_in() {
            "Qwen3.5-0.8B • Loading".to_string()
        } else if llama_url.is_some() {
            "Qwen3.5-0.8B • Local".to_string()
        } else {
            "Offline Router".to_string()
        };

        let (ai_tx, ai_req_rx) = mpsc::channel::<AiReq>();
        let (ai_resp_tx, ai_rx) = mpsc::channel::<AiResp>();
        {
            let db_for_ai = db_path.clone();
            let model_for_ai = model_path.clone();
            let url_for_ai = llama_url.clone();
            let _ = std::thread::Builder::new()
                .name("jak-ai-worker".to_string())
                .spawn(move || {
                    let Ok(ai_router) = TransitRouter::open(&db_for_ai) else {
                        return;
                    };
                    let mut assistant = LocalAssistant::with_model(model_for_ai, url_for_ai);
                    assistant.ensure_loaded();
                    let _ = ai_resp_tx.send(AiResp::EngineStatus(assistant.engine_badge()));

                    while let Ok(req) = ai_req_rx.recv() {
                        match req {
                            AiReq::SetGpsOrigin(stop_name) => {
                                assistant.gps_origin = Some(stop_name);
                            }
                            AiReq::RestoreRoute(r) => {
                                if r.status == "ok" && !r.options.is_empty() {
                                    assistant.base_origin = Some(r.origin.clone());
                                    assistant.base_destination = Some(r.destination.clone());
                                    assistant.last_origin = Some(r.origin.clone());
                                    assistant.last_destination = Some(r.destination.clone());
                                    assistant.base_waypoints = if r.waypoints.len() >= 3 {
                                        Some(r.waypoints.clone())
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
                            AiReq::ApplyFilters { filters, label } => {
                                let turn = assistant.apply_filters(&ai_router, filters, &label);
                                if ai_resp_tx.send(AiResp::Turn(turn)).is_err() {
                                    break;
                                }
                            }
                            AiReq::Query(q) => {
                                let turn = assistant.ask(&ai_router, &q);
                                if ai_resp_tx.send(AiResp::Turn(turn)).is_err() {
                                    break;
                                }
                            }
                        }
                    }
                });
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
            saved_trip: None,
            speech_queue: VecDeque::new(),
            safe_top: 0.0,
            safe_bottom: 0.0,
            keyboard_inset: 0.0,
            native_composer: false,
            input_text: String::new(),
            input_focused: false,
            prompt_requested: false,
            ai_badge: init_badge,
            ai_thinking: false,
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
        self.chat_auto_bottom = true;
        self.ai_thinking = true;
        let _ = self.ai_tx.send(AiReq::Query(trimmed.to_string()));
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
        self.chat_auto_bottom = true;
        self.ai_thinking = true;
        let _ = self.ai_tx.send(AiReq::ApplyFilters {
            filters: next,
            label: label.to_string(),
        });
    }

    /// Synchronous query (for headless `--shot` CLI captures and automated tests).
    pub fn run_query_sync(&mut self, q: &str) {
        self.run_query(q);
        let deadline = Instant::now() + Duration::from_secs(30);
        while self.ai_thinking && Instant::now() < deadline {
            match self.ai_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(AiResp::EngineStatus(s)) => self.ai_badge = s,
                Ok(AiResp::Turn(t)) => {
                    self.apply_turn(t);
                    break;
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
                AiResp::Turn(turn) => {
                    self.apply_turn(turn);
                    changed = true;
                }
            }
        }

        for _ in 0..3 {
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

        changed
    }

    pub fn wait_tiles(&mut self, gl: &Gl) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !self.tiles_in_flight.is_empty() && Instant::now() < deadline {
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
                AiResp::Turn(turn) => {
                    self.apply_turn(turn);
                    changed = true;
                }
            }
        }
        changed
    }

    pub fn is_ai_busy(&self) -> bool {
        self.ai_thinking || self.ai_badge.contains("Loading")
    }

    pub fn needs_fast_redraw(&self) -> bool {
        let zoom_animating = (self.target_zoom - self.zoom).abs() > 0.002;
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
                self.overlay_force_rebuild = true;
            }
            return;
        };
        let Some(opt) = res.options.get(self.selected_opt) else { return };
        let mut min_lon = res.origin_coord[0].min(res.destination_coord[0]);
        let mut max_lon = res.origin_coord[0].max(res.destination_coord[0]);
        let mut min_lat = res.origin_coord[1].min(res.destination_coord[1]);
        let mut max_lat = res.origin_coord[1].max(res.destination_coord[1]);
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
            text: "Halo! Aku asisten transit Jakarta 100% offline (TransJakarta, MRT, LRT, KRL). Mau ke mana hari ini?\nContoh: \"dari Halte Layur ke PIK 2\" atau \"from Blok M to Manggarai\"".to_string(),
            meta: "100% Offline • No Internet Needed".to_string(),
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
                if let Ok(msgs) = serde_json::from_str::<Vec<ChatMsg>>(&raw) {
                    if !msgs.is_empty() {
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
        }
    }

    pub fn take_speech(&mut self) -> Vec<(String, bool)> {
        self.speech_queue.drain(..).collect()
    }

    pub fn has_walk_nav(&self) -> bool {
        self.saved_trip.is_some()
    }

    /// Save the currently displayed route & option as persistent active Trip Guidance (with offline voice!).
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
            self.fit_guidance_focus();
            self.overlay_force_rebuild = true;
        }
    }

    /// Delete the saved trip from disk and stop voice guidance cleanly when done.
    pub fn delete_saved_trip(&mut self) {
        self.saved_trip = None;
        if let Some(dir) = &self.storage_dir {
            delete_trip_state(dir);
        }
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
        self.fit_guidance_focus();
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
        if first_fix && self.current_route.is_none() && (lat > -6.6 && lat < -5.9 && lon > 106.4 && lon < 107.2) {
            self.center_lon = lon;
            self.center_lat = lat;
            self.zoom = 13.8;
            self.target_zoom = 13.8;
            self.overlay_force_rebuild = true;
        }
        let near = self.router.nearest_stops_at(lat, lon, 1);
        if let Some(st) = near.first() {
            self.gps_nearest_label = Some(format!("{} [{}] ({}m)", st.name, st.stop_type, st.distance_m));
            let _ = self.ai_tx.send(AiReq::SetGpsOrigin(format!("@gps:{lat:.6},{lon:.6}|{}", st.name)));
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
        if self.map_rect.w > 1.0 && self.map_rect.h > 1.0 {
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
        }
    }

    pub fn on_pointer_down(&mut self, x: f32, y: f32) -> bool {
        self.last_pointer = (x, y);
        self.pointer_down_pos = (x, y);
        self.drag_moved = false;
        self.dragging_map = false;
        self.dragging_chat = false;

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
            let wx = lon_to_world_x(self.center_lon, self.zoom) - dx as f64;
            let wy = lat_to_world_y(self.center_lat, self.zoom) - dy as f64;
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
                        let _ = self.ai_tx.send(AiReq::SetGpsOrigin(format!("@gps:{lat:.6},{lon:.6}|{}", st.name)));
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
        if (self.label_widths_dp - dp).abs() > 0.05 {
            self.label_widths.clear();
            self.label_widths_dp = dp;
        }
        let pal = palette_for(self.theme);
        let dark = self.theme == MapTheme::AmoledBlack;
        self.hits.clear();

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

        // 2. Draw visible offline PMTiles basemap tiles (async workers + parent fallback + crisp z14 overzoom up to z18.5!)
        let z_int = (self.zoom.floor() as i32).clamp(9, 14) as u8;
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
                    if !found_parent && z_int < 14 {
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

        let status_pill_w = if portrait { 114.0 * dp } else { 196.0 * dp };
        let status_pill = Rect::new(map_rect.x + 12.0 * dp, hud_y, status_pill_w, 34.0 * dp);
        ui_batch.glass(status_pill, status_pill.h * 0.5, pal.glass_tint, dark, dp, Live::default());
        ui_batch.circle(status_pill.x + 14.0 * dp, status_pill.y + 17.0 * dp, 4.5 * dp, Rgba::hex(0x10B981));
        let pill_txt = if portrait {
            if self.gps_live { "Offline • GPS" } else { "100% Offline" }
        } else if self.gps_live {
            "100% Offline • GPS Lock"
        } else {
            "100% Offline • GPS Ready"
        };
        renderer.text(gl, &mut ui_batch, pill_txt, status_pill.x + 25.0 * dp, status_pill.y + 21.5 * dp, 11.2 * dp, status_pill_w - 30.0 * dp, pal.text, Weight::Bold);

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
        if portrait {
            add_hud_pill("Fit", 42.0 * dp, Action::FitRoute);
            add_hud_pill(theme_lbl, 64.0 * dp, Action::ToggleTheme);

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

            // Step icon badge
            let ab = Rect::new(br.x + 9.0 * dp, br.y + 10.0 * dp, 38.0 * dp, 38.0 * dp);
            ui_batch.rect(ab, if banner.is_walk { Rgba::hex(0x2563EB) } else { Rgba::hex(0x059669) }, 11.0 * dp);
            let atw = renderer.measure(banner.arrow, 17.0 * dp, 34.0 * dp, Weight::Bold);
            renderer.text(gl, &mut ui_batch, banner.arrow, ab.x + (ab.w - atw) * 0.5, ab.y + 25.0 * dp, 17.0 * dp, 34.0 * dp, Rgba::hex(0xFFFFFF), Weight::Bold);

            // Top-right compact Voice/Mute + Done (delete) controls
            let done_w = 38.0 * dp;
            let mute_w = 38.0 * dp;
            let done_r = Rect::new(br.x + br.w - done_w - 8.0 * dp, br.y + 8.0 * dp, done_w, 21.0 * dp);
            let mute_r = Rect::new(done_r.x - mute_w - 5.0 * dp, br.y + 8.0 * dp, mute_w, 21.0 * dp);
            ui_batch.rect(done_r, Rgba::hex(0xDC2626).with_alpha(0.92), 10.5 * dp);
            let dtw = renderer.measure("Done", 8.8 * dp, done_w - 4.0, Weight::Bold);
            renderer.text(gl, &mut ui_batch, "Done", done_r.x + (done_r.w - dtw) * 0.5, done_r.y + 13.8 * dp, 8.8 * dp, done_w - 4.0, Rgba::hex(0xFFFFFF), Weight::Bold);
            self.hits.push(HitBox { rect: done_r, action: Action::DeleteSavedTrip });

            let mlbl = if banner.muted { "Mute" } else { "Voice" };
            ui_batch.rect(mute_r, if banner.muted { pal.surface_2 } else { Rgba::hex(0x059669) }, 10.5 * dp);
            let mtw = renderer.measure(mlbl, 8.8 * dp, mute_w - 4.0, Weight::Bold);
            renderer.text(gl, &mut ui_batch, mlbl, mute_r.x + (mute_r.w - mtw) * 0.5, mute_r.y + 13.8 * dp, 8.8 * dp, mute_w - 4.0, Rgba::hex(0xFFFFFF), Weight::Bold);
            self.hits.push(HitBox { rect: mute_r, action: Action::ToggleGuideMute });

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
            let top_w = (mute_r.x - tx - 6.0 * dp).max(76.0 * dp);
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

        let header_h = if portrait { 76.0 * dp } else { 82.0 * dp };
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
                            if opt.walk_start.is_some() { timeline_h += 21.0 * dp; }
                            for (li, _) in opt.legs.iter().enumerate() {
                                timeline_h += 37.0 * dp;
                                if opt.transfers_detail.iter().any(|t| t.after_leg == li + 1) {
                                    timeline_h += 21.0 * dp;
                                }
                            }
                            if opt.walk_end.is_some() { timeline_h += 21.0 * dp; }
                            if opt.fare_note.is_some() { timeline_h += 18.0 * dp; }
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
                                if let Some(ws) = &opt.walk_start {
                                    ui_batch.circle(tx0 + 5.0 * dp, iy + 7.0 * dp, 3.8 * dp, Rgba::hex(0x10B981));
                                    let txt = if ws.walk_m > 1200 {
                                        format!("Last-mile {:.1} km (ojek/angkot) to {} [{}]", ws.walk_m as f64 / 1000.0, ws.stop_name, ws.stop_type)
                                    } else {
                                        format!("Walk {} m ({} min) to {} [{}]", ws.walk_m, ws.walk_min, ws.stop_name, ws.stop_type)
                                    };
                                    renderer.text(gl, &mut ui_batch, &txt, tx0 + 16.0 * dp, iy + 11.0 * dp, 10.4 * dp, text_w - 18.0 * dp, pal.muted, Weight::Regular);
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
                                    let meta = format!("{} • {} stops (~{} min) • arah {}", leg.category, leg.num_stops, leg.est_ride_min, leg.headsign);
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
                                    ui_batch.circle(tx0 + 5.0 * dp, iy + 7.0 * dp, 3.8 * dp, Rgba::hex(0xEF4444));
                                    let txt = if we.walk_m > 1200 {
                                        format!("Last-mile {:.1} km (ojek/angkot) to {}", we.walk_m as f64 / 1000.0, res.destination)
                                    } else {
                                        format!("Walk {} m ({} min) to {}", we.walk_m, we.walk_min, res.destination)
                                    };
                                    renderer.text(gl, &mut ui_batch, &txt, tx0 + 16.0 * dp, iy + 11.0 * dp, 10.4 * dp, text_w - 18.0 * dp, pal.text, Weight::Regular);
                                    iy += 21.0 * dp;
                                }
                                if let Some(note) = &opt.fare_note {
                                    renderer.text(gl, &mut ui_batch, note, tx0, iy + 10.0 * dp, 9.5 * dp, text_w, pal.green_text, Weight::Regular);
                                    iy += 18.0 * dp;
                                }
                                // Prominent Save & Start Voice Guidance / Delete Saved Trip bar
                                let btn_y = iy + 6.0 * dp;
                                let btn_h = 30.0 * dp;
                                if self.is_current_route_saved() {
                                    let del_w = 68.0 * dp;
                                    let st_r = Rect::new(tx0, btn_y, text_w - del_w - 6.0 * dp, btn_h);
                                    let del_r = Rect::new(tx0 + text_w - del_w, btn_y, del_w, btn_h);
                                    draw_clipped_card(&mut ui_batch, st_r, 9.0 * dp, pal.green_bg, Some(Rgba::hex(0x059669)), 1.0 * dp);
                                    let step_info = self
                                        .saved_trip
                                        .as_ref()
                                        .map(|g| format!("Saved Trip Active • Step {}/{}", g.state.current_step + 1, g.steps.len().max(1)))
                                        .unwrap_or_else(|| "Saved Trip Active".to_string());
                                    let stw = renderer.measure(&step_info, 10.2 * dp, st_r.w - 10.0 * dp, Weight::Bold);
                                    renderer.text(gl, &mut ui_batch, &step_info, st_r.x + (st_r.w - stw) * 0.5, st_r.y + 19.2 * dp, 10.2 * dp, st_r.w - 10.0 * dp, pal.green_text, Weight::Bold);

                                    draw_clipped_card(&mut ui_batch, del_r, 9.0 * dp, Rgba::hex(0xDC2626), None, 0.0);
                                    let dtw = renderer.measure("Delete", 10.2 * dp, del_w - 8.0 * dp, Weight::Bold);
                                    renderer.text(gl, &mut ui_batch, "Delete", del_r.x + (del_r.w - dtw) * 0.5, del_r.y + 19.2 * dp, 10.2 * dp, del_w - 8.0 * dp, Rgba::hex(0xFFFFFF), Weight::Bold);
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

        let hy = panel_rect.y + 12.0 * dp;
        renderer.text(gl, &mut ui_batch, "JakOffline", panel_rect.x + pad, hy + 15.0 * dp, 17.5 * dp, inner_w, pal.text, Weight::Bold);

        let badge_txt = if self.ai_thinking { "Qwen3.5-0.8B • Thinking…" } else { self.ai_badge.as_str() };
        let badge_w = (renderer.measure(badge_txt, 9.8 * dp, 172.0 * dp, Weight::Bold) + 16.0 * dp).clamp(108.0 * dp, 176.0 * dp);
        let tag_r = Rect::new(panel_rect.x + panel_rect.w - pad - badge_w, hy, badge_w, 21.0 * dp);
        let (tag_bg, tag_fg) = if self.ai_thinking { (pal.amber_bg, pal.amber_text) } else { (pal.green_bg, pal.green_text) };
        ui_batch.rect(tag_r, tag_bg, 10.5 * dp);
        let tw = renderer.measure(badge_txt, 9.8 * dp, badge_w - 8.0 * dp, Weight::Bold);
        renderer.text(gl, &mut ui_batch, badge_txt, tag_r.x + (tag_r.w - tw) * 0.5, tag_r.y + 14.2 * dp, 9.8 * dp, badge_w - 8.0 * dp, tag_fg, Weight::Bold);

        // Compact "Clear" button right beside the model badge whenever there is chat history or a route
        if !self.ai_thinking && (self.chat.len() > 1 || self.current_route.is_some()) {
            let clr_lbl = "Clear";
            let clr_w = (renderer.measure(clr_lbl, 9.8 * dp, 56.0 * dp, Weight::Bold) + 16.0 * dp).clamp(44.0 * dp, 58.0 * dp);
            let clr_r = Rect::new(tag_r.x - 6.0 * dp - clr_w, hy, clr_w, 21.0 * dp);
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
            "Other Route".to_string()
        };
        let cheap_lbl = if self.filters.cheaper { "✓ Cheaper" } else { "Cheaper" };
        let bus_lbl = if self.filters.bus_only { "✓ Bus Only" } else { "Bus Only" };
        let rev_lbl = if self.filters.reversed && has_route { "⇄ Reversed" } else { "Reverse" };

        let pills: [(&str, bool, bool, Action); 4] = [
            (alt_lbl.as_str(), self.filters.alt_step > 0 && has_route, has_route, Action::ToggleOther),
            (cheap_lbl, self.filters.cheaper, true, Action::ToggleCheaper),
            (bus_lbl, self.filters.bus_only, true, Action::ToggleBusOnly),
            (rev_lbl, self.filters.reversed && has_route, has_route, Action::ToggleReverse),
        ];
        let py = hy + 28.0 * dp;
        let ph = 26.0 * dp;
        let mw = (inner_w - 18.0 * dp) / 4.0;
        let dim_fg = Rgba([pal.muted.0[0], pal.muted.0[1], pal.muted.0[2], 0.42]);
        let dim_border = Rgba([pal.border.0[0], pal.border.0[1], pal.border.0[2], 0.45]);
        for (i, (lbl, is_active, enabled, act)) in pills.into_iter().enumerate() {
            let r = Rect::new(panel_rect.x + pad + i as f32 * (mw + 6.0 * dp), py, mw, ph);
            let (bg, fg, border_c) = if !enabled {
                (pal.bg, dim_fg, dim_border)
            } else if is_active {
                (pal.btn_bg, pal.btn_text, pal.btn_bg)
            } else {
                (pal.surface_2, pal.text, pal.border)
            };
            ui_batch.rect(r, bg, 13.0 * dp);
            ui_batch.outline(r, border_c, 13.0 * dp, if is_active { 1.4 * dp } else { 1.0 * dp });
            let tw = renderer.measure(lbl, 9.8 * dp, mw - 6.0, Weight::Bold);
            renderer.text(gl, &mut ui_batch, lbl, r.x + (mw - tw) * 0.5, r.y + ph * 0.66, 9.8 * dp, mw - 6.0, fg, Weight::Bold);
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
    }
}
