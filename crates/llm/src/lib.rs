//! Local 100% offline Jakarta transit AI assistant:
//! - Priority 1: In-process fine-tuned Qwen3.5-0.8B GGUF via embedded static llama.cpp (Vulkan / Metal / BLAS / CPU)
//! - Priority 2: Local OpenAI-compatible llama-server HTTP endpoint (if configured)
//! - Priority 3: Fast pure-Rust natural-language fallback

pub mod llama_ffi;

use jak_router::{RouteQueryOptions, RouteResponse, TransitRouter};
use llama_ffi::EmbeddedLlm;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

const SYSTEM_PROMPT: &str = "You are an offline Jakarta transit guide (TransJakarta, Mikrotrans, MRT, LRT, KRL, KA Bandara). Always call find_route before answering. Keep exact stop names/qualifiers and prior origin/destination on follow-ups.";

const COMPACT_SYSTEM_PROMPT: &str = "Extract Jakarta transit route as: origin|destination or origin|destination|flags (W:wp1;wp2, S, B, T:HH:MM). Keep exact stop names & prior origin/dest on follow-ups.";

const TOOLS_BLOCK: &str = r#"# Tools

You have access to the following functions:

<tools>
{"type":"function","function":{"name":"find_route","description":"Find Jakarta transit routes.","parameters":{"type":"object","properties":{"origin":{"type":"string"},"destination":{"type":"string"},"waypoints":{"type":"string","description":"Optional intermediate stopover(s) separated by | in order"},"time":{"type":"string"},"brt_only":{"type":"boolean"},"prefer_seat":{"type":"boolean","description":"Prefer earlier transfer stop near route start for better seat chance"}},"required":["origin","destination"]}}}
</tools>

Reply ONLY in this XML format:
<tool_call>
<function=find_route>
<parameter=origin>
value
</parameter>
<parameter=destination>
value
</parameter>
</function>
</tool_call>"#;

/// Explicit UI filter flags synchronized between UI pills and the assistant.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RouteFilters {
    pub cheaper: bool,
    pub bus_only: bool,
    pub prefer_seat: bool,
    pub reversed: bool,
    pub alt_step: usize,
    pub access_profile: jak_router::AccessProfile,
    pub tariff_mode: jak_router::TariffMode,
}

#[derive(Clone, Debug)]
pub struct AssistantTurn {
    pub user: String,
    pub reply: String,
    pub route: Option<RouteResponse>,
    pub engine: String,
    pub llm_ms: f64,
    pub filters: RouteFilters,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
struct HistoryPair {
    user: String,
    origin: String,
    destination: String,
    summary: String,
}

pub struct LocalAssistant {
    pub llama_url: Option<String>,
    pub model_path: Option<PathBuf>,
    embedded: Option<EmbeddedLlm>,
    load_attempted: bool,
    allow_lazy_load: bool,
    model_loading: bool,
    pub base_origin: Option<String>,
    pub base_destination: Option<String>,
    pub base_waypoints: Option<Vec<String>>,
    pub last_origin: Option<String>,
    pub last_destination: Option<String>,
    pub gps_origin: Option<String>,
    pub pending_destination: Option<String>,
    pub filters: RouteFilters,
    pub shown_combos: Vec<Vec<String>>,
    history: Vec<HistoryPair>,
}

impl LocalAssistant {
    pub fn new(llama_url: Option<String>) -> Self {
        Self::with_model(None, llama_url)
    }

    pub fn with_model(model_path: Option<PathBuf>, llama_url: Option<String>) -> Self {
        Self {
            llama_url,
            model_path,
            embedded: None,
            load_attempted: false,
            allow_lazy_load: true,
            model_loading: false,
            base_origin: None,
            base_destination: None,
            base_waypoints: None,
            last_origin: None,
            last_destination: None,
            gps_origin: None,
            pending_destination: None,
            filters: RouteFilters::default(),
            shown_combos: Vec::new(),
            history: Vec::new(),
        }
    }

    pub fn static_prefix_for(is_compact: bool) -> String {
        if is_compact {
            format!("<|im_start|>system\n{COMPACT_SYSTEM_PROMPT}")
        } else {
            format!("<|im_start|>system\n{TOOLS_BLOCK}\n\n{SYSTEM_PROMPT}")
        }
    }

    /// Load and prefix-warm an on-device model completely off the request-handling thread
    /// so queries answer instantly via rule parser + RAPTOR while heavy CoreML/GGUF load runs.
    pub fn load_and_warm_model(path: &Path) -> Result<EmbeddedLlm, String> {
        let threads = if cfg!(target_os = "android") {
            4
        } else {
            let max_threads = if cfg!(target_os = "ios") { 4 } else { 6 };
            std::thread::available_parallelism()
                .map(|n| (n.get() as i32).clamp(2, max_threads))
                .unwrap_or(4)
        };
        let t0 = Instant::now();
        let mut llm = EmbeddedLlm::load(path, 2048, threads)?;
        let static_prefix = Self::static_prefix_for(llm.is_compact);
        let _ = llm.warmup_prefix(&static_prefix);
        eprintln!(
            "[jak-llm] Loaded on-device GGUF {} on {} (compact={}) in {:.0} ms ({} threads, prefix warmed)",
            llm.model_name,
            llm.backend_name,
            llm.is_compact,
            t0.elapsed().as_secs_f64() * 1000.0,
            threads
        );
        Ok(llm)
    }

    pub fn set_allow_lazy_load(&mut self, allow: bool) {
        self.allow_lazy_load = allow;
    }

    pub fn set_model_loading(&mut self, loading: bool) {
        self.model_loading = loading;
    }

    pub fn attach_embedded(&mut self, model_path: PathBuf, llm: EmbeddedLlm) {
        self.model_path = Some(model_path);
        self.embedded = Some(llm);
        self.load_attempted = true;
        self.model_loading = false;
    }

    pub fn mark_model_load_failed(&mut self) {
        self.load_attempted = true;
        self.model_loading = false;
    }

    pub fn ensure_loaded(&mut self) -> bool {
        if self.embedded.is_some() {
            return true;
        }
        if self.load_attempted || !self.allow_lazy_load {
            return false;
        }
        self.load_attempted = true;
        let Some(path) = self.model_path.clone() else {
            return false;
        };
        match Self::load_and_warm_model(&path) {
            Ok(llm) => {
                self.embedded = Some(llm);
                self.model_loading = false;
                true
            }
            Err(e) => {
                eprintln!("[jak-llm] Embedded GGUF load skipped: {e}");
                self.model_loading = false;
                false
            }
        }
    }

    pub fn load_new_model(&mut self, path: PathBuf) -> bool {
        self.embedded = None;
        self.model_path = Some(path);
        self.load_attempted = false;
        self.ensure_loaded()
    }

    pub fn reload_lora(&mut self, base_path: &Path, lora_path: &Path, medusa_path: Option<&Path>) -> bool {
        let same_base = self
            .model_path
            .as_deref()
            .is_some_and(|p| p == base_path);
        if same_base {
            if let Some(llm) = &mut self.embedded {
                if llm.reload_lora(lora_path, medusa_path) {
                    if llm.is_compact {
                        let _ = llm.warmup_prefix(&format!("<|im_start|>system\n{COMPACT_SYSTEM_PROMPT}"));
                    }
                    return true;
                }
            }
        }
        self.load_new_model(base_path.to_path_buf())
    }

    pub fn engine_badge(&self) -> String {
        if let Some(llm) = &self.embedded {
            format!("Qwen3.5-0.8B • {}", llm.backend_name)
        } else if self.model_loading
            || (!self.load_attempted
                && self.model_path.as_ref().is_some_and(|p| p.exists())
                && EmbeddedLlm::compiled_in())
        {
            "Qwen3.5-0.8B • Loading".to_string()
        } else if self.llama_url.is_some() {
            "Qwen3.5-0.8B • Local".to_string()
        } else {
            "Local Router".to_string()
        }
    }

    /// Silently sync pre-query filter preferences (Cheaper / Bus Only) before a route exists.
    pub fn sync_filters(&mut self, new_filters: RouteFilters) {
        self.filters = new_filters;
    }

    pub fn set_gps_origin(&mut self, new_gps: String) {
        self.gps_origin = Some(new_gps.clone());
        // If prior conversation origin was GPS-based ("@gps:..." or restored "My Location (...)"),
        // refresh it immediately so follow-ups & un-cleared chats never reuse a stale GPS location!
        if self.last_origin.as_deref().is_some_and(is_gps_origin) {
            self.last_origin = Some(new_gps.clone());
        }
        if self.base_origin.as_deref().is_some_and(is_gps_origin) {
            self.base_origin = Some(new_gps.clone());
        }
        if let Some(wps) = &mut self.base_waypoints {
            if wps.first().is_some_and(|w| is_gps_origin(w)) {
                wps[0] = new_gps;
            }
        }
    }

    fn live_fallback_origin(&self, user_text: &str) -> Option<String> {
        let keep_prior_explicit = self
            .last_origin
            .as_deref()
            .is_some_and(|lo| !is_gps_origin(lo))
            && (self.gps_origin.is_none() || is_prior_route_followup(user_text));
        if keep_prior_explicit {
            self.last_origin.clone()
        } else {
            self.gps_origin.clone().or_else(|| self.last_origin.clone())
        }
    }

    pub fn reset_conversation(&mut self) {
        self.base_origin = None;
        self.base_destination = None;
        self.base_waypoints = None;
        self.last_origin = None;
        self.last_destination = None;
        self.pending_destination = None;
        self.filters = RouteFilters::default();
        self.shown_combos.clear();
        self.history.clear();
    }

    /// Re-run the current route with explicit UI filter toggles (Cheaper / Bus Only / Reverse / Other Route).
    pub fn apply_filters(&mut self, router: &TransitRouter, new_filters: RouteFilters, label: &str) -> AssistantTurn {
        let (Some(bo), Some(bd)) = (self.base_origin.clone(), self.base_destination.clone()) else {
            self.filters = new_filters;
            return AssistantTurn {
                user: label.to_string(),
                reply: "Ask for a route first (e.g. \"dari Halte Layur ke PIK 2\"), and I'll apply your active filters.".to_string(),
                route: None,
                engine: "Filter".to_string(),
                llm_ms: 0.0,
                filters: self.filters.clone(),
            };
        };

        let reset_alts = new_filters.alt_step == 0
            || new_filters.cheaper != self.filters.cheaper
            || new_filters.bus_only != self.filters.bus_only
            || new_filters.prefer_seat != self.filters.prefer_seat
            || new_filters.reversed != self.filters.reversed
            || new_filters.access_profile != self.filters.access_profile
            || new_filters.tariff_mode != self.filters.tariff_mode;
        if reset_alts {
            self.shown_combos.clear();
        }
        self.filters = new_filters;

        let opts = self.build_query_options(None);
        let res = if let Some(mut wps) = self.base_waypoints.clone() {
            if self.filters.reversed {
                wps.reverse();
            }
            let r = router.find_multi_route(&wps, &opts);
            self.record_shown(&r);
            self.last_origin = Some(if wps[0].starts_with("@gps:") { wps[0].clone() } else { r.origin.clone() });
            self.last_destination = Some(if wps.last().unwrap().starts_with("@gps:") { wps.last().unwrap().clone() } else { r.destination.clone() });
            r
        } else {
            let (orig, dest) = if self.filters.reversed { (bd, bo) } else { (bo, bd) };
            let r = router.find_route(&orig, &dest, &opts);
            self.record_shown(&r);
            self.last_origin = Some(if orig.starts_with("@gps:") { orig } else { r.origin.clone() });
            self.last_destination = Some(if dest.starts_with("@gps:") { dest } else { r.destination.clone() });
            r
        };

        let reply = format_detailed_reply(&res, false, &self.filters);
        AssistantTurn {
            user: label.to_string(),
            reply,
            route: Some(res),
            engine: "RAPTOR".to_string(),
            llm_ms: 0.0,
            filters: self.filters.clone(),
        }
    }

    fn build_query_options(&self, time_str: Option<&str>) -> RouteQueryOptions {
        let mut opts = RouteQueryOptions {
            time_str: time_str.map(|s| s.to_string()),
            prefer_seat: self.filters.prefer_seat,
            access_profile: self.filters.access_profile,
            tariff_mode: self.filters.tariff_mode,
            ..Default::default()
        };
        if self.filters.cheaper {
            opts.preference = "cheapest".to_string();
        } else if self.filters.alt_step > 0 {
            opts.preference = "alternative".to_string();
        }
        if self.filters.bus_only {
            opts.avoid_modes.push("rail".to_string());
        }
        if self.filters.alt_step > 0 && !self.shown_combos.is_empty() {
            opts.exclude_combos = self.shown_combos.clone();
            // Only softly avoid NON-bottleneck routes (never avoid a route that appears in ALL shown combos,
            // e.g. T31 into PIK 2, otherwise RAPTOR is forced into absurd detours!)
            let mut route_counts: HashMap<String, usize> = HashMap::new();
            for combo in &self.shown_combos {
                let uniq: HashSet<&String> = combo.iter().collect();
                for r in uniq {
                    *route_counts.entry(r.clone()).or_insert(0) += 1;
                }
            }
            let total_combos = self.shown_combos.len();
            // Avoid non-bottleneck routes from the first/primary shown combo
            if let Some(first_combo) = self.shown_combos.first() {
                for r in first_combo {
                    let c = route_counts.get(r).copied().unwrap_or(0);
                    if total_combos == 1 || c < total_combos {
                        // Also never penalize airport/unique terminal trunk lines if they're the last leg of a 2+ combo
                        if !opts.avoid_routes.contains(r) {
                            opts.avoid_routes.push(r.clone());
                        }
                    }
                }
            }
            // If only 1 combo shown so far and it has >=2 legs, don't penalize the final feeder/trunk leg
            // (often the sole route serving the destination like T31/SH1)
            if total_combos == 1 && opts.avoid_routes.len() >= 2 {
                opts.avoid_routes.pop();
            }
        }
        opts
    }

    fn record_shown(&mut self, res: &RouteResponse) {
        if res.status != "ok" {
            return;
        }
        // Only record Option 1 (the primary displayed route) when cycling alternatives,
        // so Option 2 and 3 remain discoverable on the next Alt click if needed, OR record top 2.
        if let Some(o) = res.options.first() {
            let combo: Vec<String> = o.legs.iter().map(|l| l.route.clone()).collect();
            if !self.shown_combos.contains(&combo) {
                self.shown_combos.push(combo);
            }
        }
    }

    pub fn ask(&mut self, router: &TransitRouter, user_text: &str) -> AssistantTurn {
        let trimmed = user_text.trim();
        let lower = trimmed.to_lowercase();
        let is_id = looks_indonesian(trimmed);

        let is_alt = ["other route", "another route", "alternative", "longer", "rute lain", "jalur lain", "alternatif", "cara lain"]
            .iter()
            .any(|k| lower.contains(k));
        let is_cheap = ["cheaper", "cheapest", "termurah", "paling murah", "lebih murah", "hemat"]
            .iter()
            .any(|k| lower.contains(k));
        let is_bus_only = ["bus only", "tj only", "tj aja", "bus aja", "no train", "tanpa kereta", "tanpa krl", "brt aja"]
            .iter()
            .any(|k| lower.contains(k));
        let is_reverse = ["going back", "go back", "pulang", "balik", "reverse"]
            .iter()
            .any(|k| lower.contains(k));
        let is_seat = [
            "dapet duduk", "dapat duduk", "dapet kursi", "dapat kursi", "biar duduk",
            "get a seat", "better seat", "seat chance", "prefer seat", "early board",
            "earlier stop", "closer to start", "near terminus", "halte awal", "naik dari awal",
            "biar ga berdiri", "biar gak berdiri", "gak berdiri", "ga berdiri",
        ]
        .iter()
        .any(|k| lower.contains(k));

        let is_short_followup = (is_alt || is_cheap || is_bus_only || is_reverse || is_seat)
            && trimmed.split_whitespace().count() <= 5
            && !lower.contains(" ke ")
            && !lower.contains(" to ");

        if is_short_followup {
            let mut next_f = self.filters.clone();
            if is_alt {
                next_f.alt_step = (next_f.alt_step + 1) % 4;
            }
            if is_cheap {
                next_f.cheaper = !next_f.cheaper;
                next_f.alt_step = 0;
            }
            if is_bus_only {
                next_f.bus_only = !next_f.bus_only;
                next_f.alt_step = 0;
            }
            if is_seat {
                next_f.prefer_seat = !next_f.prefer_seat;
                next_f.alt_step = 0;
            }
            if is_reverse {
                next_f.reversed = !next_f.reversed;
                next_f.alt_step = 0;
            }
            return self.apply_filters(router, next_f, trimmed);
        }

        // If we previously asked "Where are you starting from to go to X?", let a short origin reply complete it!
        if let Some(pd) = self.pending_destination.clone() {
            let has_dest_kw = [" ke ", " to ", "mau ke ", "going to ", "->", "→"]
                .iter()
                .any(|k| lower.contains(k));
            if !has_dest_kw && trimmed.len() <= 60 {
                let mut cand_orig = trimmed.trim().to_string();
                for pref in ["dari ", "from ", "di ", "aku di ", "gua di ", "gue di ", "saya di ", "i am at ", "i'm at ", "at "] {
                    if cand_orig.to_lowercase().starts_with(pref) {
                        cand_orig = cand_orig[pref.len()..].trim().to_string();
                        break;
                    }
                }
                if !is_placeholder_place(&cand_orig) {
                    self.pending_destination = None;
                    let opts = self.build_query_options(None);
                    let res = router.find_route(&cand_orig, &pd, &opts);
                    if res.status == "ok" {
                        self.base_origin = Some(res.origin.clone());
                        self.base_destination = Some(res.destination.clone());
                        self.last_origin = Some(res.origin.clone());
                        self.last_destination = Some(res.destination.clone());
                        self.record_shown(&res);
                    }
                    let reply = format_detailed_reply(&res, is_id, &self.filters);
                    return AssistantTurn {
                        user: trimmed.to_string(),
                        reply,
                        route: Some(res),
                        engine: "Follow-up".to_string(),
                        llm_ms: 0.0,
                        filters: self.filters.clone(),
                    };
                }
            }
        }

        // If no embedded model is ready yet (either absent or still loading asynchronously),
        // let the deterministic multi-stop parser run directly so queries answer immediately!
        if self.embedded.is_none() && (self.model_path.is_none() || self.model_loading || !self.allow_lazy_load) {
            if let Some((mut wps, has_explicit_origin)) = extract_multi_stops(trimmed) {
                if !has_explicit_origin {
                    let fallback_orig = self.live_fallback_origin(trimmed);
                    if let Some(fo) = fallback_orig {
                        wps.insert(0, fo);
                    } else {
                        let chain_txt = wps.join(" → ");
                        self.pending_destination = Some(chain_txt.clone());
                        let msg = if is_id {
                            format!("Mau berangkat dari mana untuk rute {chain_txt}? (GPS belum terkunci — sebutkan halte/daerah asalmu)")
                        } else {
                            format!("Where are you starting from for {chain_txt}? (No GPS lock yet — mention your starting stop/area)")
                        };
                        return AssistantTurn {
                            user: trimmed.to_string(),
                            reply: msg,
                            route: None,
                            engine: "Multi-Stop".to_string(),
                            llm_ms: 0.0,
                            filters: self.filters.clone(),
                        };
                    }
                }
                if wps.len() >= 3 {
                    self.pending_destination = None;
                    if is_cheap { self.filters.cheaper = true; }
                    if is_bus_only { self.filters.bus_only = true; }
                    self.filters.alt_step = 0;
                    self.filters.reversed = false;
                    self.shown_combos.clear();
                    let opts = self.build_query_options(None);
                    let res = router.find_multi_route(&wps, &opts);
                    if res.status == "ok" {
                        let stored_wps: Vec<String> = wps
                            .iter()
                            .enumerate()
                            .map(|(i, raw)| {
                                if raw.starts_with("@gps:") { raw.clone() } else { res.waypoints.get(i).cloned().unwrap_or_else(|| raw.clone()) }
                            })
                            .collect();
                        self.base_origin = Some(stored_wps[0].clone());
                        self.base_destination = Some(stored_wps.last().unwrap().clone());
                        self.base_waypoints = Some(stored_wps.clone());
                        self.last_origin = Some(stored_wps[0].clone());
                        self.last_destination = Some(stored_wps.last().unwrap().clone());
                        self.record_shown(&res);
                    }
                    let reply = format_detailed_reply(&res, is_id, &self.filters);
                    return AssistantTurn {
                        user: trimmed.to_string(),
                        reply,
                        route: Some(res),
                        engine: "Multi-Stop RAPTOR".to_string(),
                        llm_ms: 0.0,
                        filters: self.filters.clone(),
                    };
                }
            }
        }

        // New or follow-up natural-language query -> run fine-tuned Qwen3.5-0.8B (LoRA v2 supports both single & multi-stop waypoints!)
        let mut engine = "Rule Parser".to_string();
        let mut llm_ms = 0.0;
        let mut time_str: Option<String> = None;
        let mut brt_only_override = false;
        let mut seat_override = false;
        let mut llm_waypoints: Vec<String> = Vec::new();

        let (raw_orig, raw_dest) = if let Some((o, d, wps, time_opt, brt_only, seat_flag, elapsed, backend)) = self.extract_via_embedded_llm(trimmed) {
            engine = format!("Qwen3.5-0.8B ({backend})");
            llm_ms = elapsed;
            llm_waypoints = wps;
            time_str = time_opt;
            brt_only_override = brt_only;
            seat_override = seat_flag;
            (o, d)
        } else if let Some((o, d, elapsed)) = self.extract_pair_via_http_llm(trimmed) {
            engine = "Qwen3.5-0.8B (HTTP)".to_string();
            llm_ms = elapsed;
            (o, d)
        } else {
            self.extract_pair(trimmed)
        };

        let mut orig = if is_placeholder_place(&raw_orig) { String::new() } else { raw_orig };
        let mut dest = if is_placeholder_place(&raw_dest) { String::new() } else { raw_dest };
        // If LLM returned placeholder(s) (e.g. "value" when no GPS/prior context), rescue origin/destination via rule extractor
        if orig.is_empty() || dest.is_empty() {
            let (fo, fd) = self.extract_pair(trimmed);
            if orig.is_empty() && !is_placeholder_place(&fo) {
                orig = fo;
            }
            if dest.is_empty() && !is_placeholder_place(&fd) {
                dest = fd;
            }
        }
        // Guard against 4-bit ANE echoing stale prior destination on a destination-swap follow-up ("kalo ke manggarai?")
        if is_prior_route_followup(trimmed) {
            if let Some(ld) = &self.last_destination {
                let ld_lbl = gps_label(ld).to_lowercase();
                if !ld_lbl.is_empty()
                    && dest.to_lowercase() == ld_lbl
                    && !lower.contains(&ld_lbl)
                {
                    let (_, fd) = self.extract_pair(trimmed);
                    if !fd.is_empty() && !is_placeholder_place(&fd) && fd.to_lowercase() != ld_lbl {
                        dest = fd;
                    }
                }
            }
        }

        let final_orig = if orig.is_empty() {
            self.live_fallback_origin(trimmed).unwrap_or_default()
        } else {
            orig
        };
        let final_dest = dest;

        if final_orig.is_empty() && !final_dest.is_empty() {
            self.pending_destination = Some(final_dest.clone());
            let msg = if is_id {
                format!("Mau berangkat dari mana ke {final_dest}? (GPS belum terkunci — sebutkan halte/daerah asalmu, misal \"Halte Layur\" atau \"PIK 2\")")
            } else {
                format!("Where are you starting from to go to {final_dest}? (No GPS lock yet — tell me your starting stop/area, e.g. \"Halte Layur\")")
            };
            return AssistantTurn {
                user: trimmed.to_string(),
                reply: msg,
                route: None,
                engine,
                llm_ms,
                filters: self.filters.clone(),
            };
        }

        if final_orig.is_empty() || final_dest.is_empty() {
            let msg = if is_id {
                "Sebutkan asal dan tujuan ya, misalnya: \"dari Halte Layur ke PIK 2\" atau \"dari Blok M ke Stasiun Manggarai\"."
            } else {
                "Please mention both origin and destination, e.g. \"from Halte Layur to PIK 2\"."
            };
            return AssistantTurn {
                user: trimmed.to_string(),
                reply: msg.to_string(),
                route: None,
                engine,
                llm_ms,
                filters: self.filters.clone(),
            };
        }
        self.pending_destination = None;

        // Update filter flags if user mentioned them inline
        if is_cheap {
            self.filters.cheaper = true;
        }
        if is_bus_only {
            self.filters.bus_only = true;
        }
        if is_seat || seat_override {
            self.filters.prefer_seat = true;
        }
        if is_alt && !(is_seat || seat_override) {
            self.filters.alt_step += 1;
        } else if self.last_origin.as_deref() != Some(final_orig.as_str())
            || self.last_destination.as_deref() != Some(final_dest.as_str())
            || !llm_waypoints.is_empty()
        {
            self.filters.alt_step = 0;
            self.filters.reversed = false;
            self.shown_combos.clear();
        }

        let mut opts = self.build_query_options(time_str.as_deref());
        if brt_only_override {
            opts.brt_only = true;
        }
        if is_seat || seat_override {
            opts.prefer_seat = true;
        }

        // Clean intermediate waypoints from LoRA v2; also keep explicit multi-hop connector safety net
        let mut full_chain: Option<Vec<String>> = None;
        let clean_wps: Vec<String> = llm_waypoints
            .into_iter()
            .filter(|w| {
                !w.is_empty()
                    && !is_placeholder_place(w)
                    && !w.eq_ignore_ascii_case(gps_label(&final_orig))
                    && !w.eq_ignore_ascii_case(&final_dest)
            })
            .collect();
        if !clean_wps.is_empty() {
            let mut ch = Vec::with_capacity(clean_wps.len() + 2);
            ch.push(final_orig.clone());
            ch.extend(clean_wps);
            ch.push(final_dest.clone());
            full_chain = Some(ch);
        } else if let Some((mut rule_wps, has_exp)) = extract_multi_stops(trimmed) {
            if !has_exp {
                rule_wps.insert(0, final_orig.clone());
            } else if let Some(go) = &self.gps_origin {
                let lbl = gps_label(go);
                if !lbl.is_empty() && rule_wps[0].eq_ignore_ascii_case(lbl) && !trimmed.to_lowercase().contains(&lbl.to_lowercase()) {
                    rule_wps[0] = go.clone();
                }
            }
            if rule_wps.len() >= 3 {
                full_chain = Some(rule_wps);
            }
        }

        let res = if let Some(chain) = full_chain {
            let r = router.find_multi_route(&chain, &opts);
            if r.status == "ok" {
                let stored_wps: Vec<String> = chain
                    .iter()
                    .enumerate()
                    .map(|(i, raw)| {
                        if raw.starts_with("@gps:") { raw.clone() } else { r.waypoints.get(i).cloned().unwrap_or_else(|| raw.clone()) }
                    })
                    .collect();
                self.base_origin = Some(stored_wps[0].clone());
                self.base_destination = Some(stored_wps.last().unwrap().clone());
                self.base_waypoints = Some(stored_wps.clone());
                self.last_origin = Some(stored_wps[0].clone());
                self.last_destination = Some(stored_wps.last().unwrap().clone());
                self.record_shown(&r);
            }
            r
        } else {
            let mut r = router.find_route(&final_orig, &final_dest, &opts);
            let mut used_orig = final_orig.clone();
            let mut used_dest = final_dest.clone();
            // If an 8K-vocab neural head misspelled a rare place name (e.g. "treasury" -> "treasy"),
            // rescue cleanly using the verbatim user-typed span from the rule extractor!
            if r.status == "not_found" {
                let (ro, rd) = self.extract_pair(trimmed);
                let try_o = if !ro.is_empty() && !is_placeholder_place(&ro) { ro } else { final_orig.clone() };
                let try_d = if !rd.is_empty() && !is_placeholder_place(&rd) { rd } else { final_dest.clone() };
                if try_o != final_orig || try_d != final_dest {
                    let retry = router.find_route(&try_o, &try_d, &opts);
                    if retry.status == "ok" {
                        used_orig = try_o;
                        used_dest = try_d;
                        r = retry;
                    }
                }
            }
            if r.status == "ok" {
                let stored_orig = if used_orig.starts_with("@gps:") { used_orig } else { r.origin.clone() };
                let stored_dest = if used_dest.starts_with("@gps:") { used_dest } else { r.destination.clone() };
                self.base_origin = Some(stored_orig.clone());
                self.base_destination = Some(stored_dest.clone());
                self.base_waypoints = None;
                self.last_origin = Some(stored_orig);
                self.last_destination = Some(stored_dest);
                self.record_shown(&r);
            }
            r
        };

        let reply = format_detailed_reply(&res, is_id, &self.filters);
        if res.status == "ok" {
            self.history.push(HistoryPair {
                user: trimmed.to_string(),
                origin: res.origin.clone(),
                destination: res.destination.clone(),
                summary: reply.clone(),
            });
            if self.history.len() > 3 {
                self.history.remove(0);
            }
        }

        AssistantTurn {
            user: trimmed.to_string(),
            reply,
            route: Some(res),
            engine,
            llm_ms,
            filters: self.filters.clone(),
        }
    }

    fn build_qwen35_tool_prompt(&self, user_text: &str) -> String {
        let mut p = String::with_capacity(1536);
        p.push_str("<|im_start|>system\n");
        p.push_str(TOOLS_BLOCK);
        p.push_str("\n\n");
        p.push_str(SYSTEM_PROMPT);
        let explicit_new_route = has_explicit_new_route(user_text);
        let prior_is_explicit = self.last_origin.as_deref().is_some_and(|lo| !is_gps_origin(lo));
        let use_prior_for_prompt = !explicit_new_route
            && self.last_destination.is_some()
            && prior_is_explicit
            && (self.gps_origin.is_none() || is_prior_route_followup(user_text));
        if use_prior_for_prompt {
            if let (Some(lo), Some(ld)) = (&self.last_origin, &self.last_destination) {
                p.push_str(&format!("\nPrior route: origin=\"{}\", destination=\"{}\".", gps_label(lo), gps_label(ld)));
            }
        } else if !explicit_new_route {
            if let Some(go) = &self.gps_origin {
                p.push_str(&format!("\nUser GPS nearest stop: \"{}\".", gps_label(go)));
            } else if let (Some(lo), Some(ld)) = (&self.last_origin, &self.last_destination) {
                p.push_str(&format!("\nPrior route: origin=\"{}\", destination=\"{}\".", gps_label(lo), gps_label(ld)));
            }
        }
        p.push_str("<|im_end|>\n");

        p.push_str("<|im_start|>user\n");
        p.push_str(user_text);
        p.push_str("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        p
    }

    fn build_compact_route_prompt(&self, user_text: &str) -> String {
        let mut p = String::with_capacity(384);
        p.push_str("<|im_start|>system\n");
        p.push_str(COMPACT_SYSTEM_PROMPT);
        let explicit_new_route = has_explicit_new_route(user_text);
        let prior_is_explicit = self.last_origin.as_deref().is_some_and(|lo| !is_gps_origin(lo));
        let use_prior_for_prompt = !explicit_new_route
            && self.last_destination.is_some()
            && prior_is_explicit
            && (self.gps_origin.is_none() || is_prior_route_followup(user_text));
        if use_prior_for_prompt {
            if let (Some(lo), Some(ld)) = (&self.last_origin, &self.last_destination) {
                p.push_str(&format!("\nPrior: origin=\"{}\", destination=\"{}\"", gps_label(lo), gps_label(ld)));
            }
        } else if !explicit_new_route {
            if let Some(go) = &self.gps_origin {
                p.push_str(&format!("\nGPS: \"{}\"", gps_label(go)));
            } else if let (Some(lo), Some(ld)) = (&self.last_origin, &self.last_destination) {
                p.push_str(&format!("\nPrior: origin=\"{}\", destination=\"{}\"", gps_label(lo), gps_label(ld)));
            }
        }
        p.push_str("<|im_end|>\n<|im_start|>user\n");
        p.push_str(user_text);
        p.push_str("<|im_end|>\n<|im_start|>assistant\n");
        p
    }

    fn extract_via_embedded_llm(&mut self, user_text: &str) -> Option<(String, String, Vec<String>, Option<String>, bool, bool, f64, String)> {
        if self.embedded.is_none() {
            if !self.allow_lazy_load || self.model_loading || !self.ensure_loaded() {
                return None;
            }
        }
        let is_compact = self.embedded.as_ref().is_some_and(|l| l.is_compact);
        let prompt = if is_compact {
            self.build_compact_route_prompt(user_text)
        } else {
            self.build_qwen35_tool_prompt(user_text)
        };
        // Mode 3 = compact 1-line protocol (`origin|dest|flags`); Mode 2 = legacy XML fast-jump.
        let (mode, max_toks) = if is_compact { (3, 40) } else { (2, 112) };
        let t0 = Instant::now();
        let llm = self.embedded.as_mut()?;
        let backend = llm.backend_name.clone();
        let raw = llm.complete_mode(&prompt, max_toks, mode).ok()?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!("[jak-llm] Qwen3.5-0.8B/{} ({:.1} ms) -> {}", backend, elapsed_ms, raw.replace('\n', " "));

        let params = parse_qwen_tool_params(&raw)?;
        let mut o = params.get("origin").cloned().unwrap_or_default().trim().to_string();
        let d = params
            .get("destination")
            .or_else(|| params.get("place"))
            .cloned()
            .unwrap_or_default()
            .trim()
            .to_string();
        if is_placeholder_place(&o) {
            o.clear();
        }
        if d.is_empty() && o.is_empty() {
            return None;
        }
        if o.eq_ignore_ascii_case(&d) || o.is_empty() {
            if let Some(po) = self.live_fallback_origin(user_text) {
                o = po;
            }
        } else if let Some(go) = &self.gps_origin {
            let lbl = gps_label(go);
            let user_l = user_text.to_lowercase();
            // Always upgrade a GPS-derived nearest stop label (or stale GPS label) to exact live @gps:lat,lon|label
            if (!lbl.is_empty() && o.eq_ignore_ascii_case(lbl) && !user_l.contains(&lbl.to_lowercase()))
                || is_gps_origin(&o)
            {
                o = go.clone();
            }
        }
        let waypoints: Vec<String> = params
            .get("waypoints")
            .map(|w| {
                w.split(|c| c == '|' || c == ';')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        let time_opt = params.get("time").map(|s| s.trim().to_string()).filter(|s| s.contains(':'));
        let brt_only = params
            .get("brt_only")
            .map(|s| s.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let prefer_seat = params
            .get("prefer_seat")
            .map(|s| s.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        Some((o, d, waypoints, time_opt, brt_only, prefer_seat, elapsed_ms, backend))
    }

    fn extract_pair_via_http_llm(&self, user_text: &str) -> Option<(String, String, f64)> {
        let url = self.llama_url.as_ref()?;
        let t0 = Instant::now();
        let body = json!({
            "messages": [
                {"role": "system", "content": format!(
                    "Extract origin and destination for Jakarta transit. Prior origin: {:?}, prior destination: {:?}. Call find_route.",
                    self.last_origin, self.last_destination
                )},
                {"role": "user", "content": user_text}
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "find_route",
                    "description": "Find Jakarta transit route",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "origin": {"type": "string"},
                            "destination": {"type": "string"}
                        },
                        "required": ["origin", "destination"]
                    }
                }
            }],
            "tool_choice": "required",
            "temperature": 0.0,
            "max_tokens": 96
        });
        let payload = serde_json::to_string(&body).ok()?;
        let raw = ureq::post(&format!("{}/v1/chat/completions", url.trim_end_matches('/')))
            .header("Content-Type", "application/json")
            .config()
            .timeout_global(Some(std::time::Duration::from_secs(6)))
            .build()
            .send(payload.as_bytes())
            .ok()?
            .body_mut()
            .read_to_string()
            .ok()?;
        let resp: Value = serde_json::from_str(&raw).ok()?;
        let args_val = &resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"];
        let args: Value = if let Some(s) = args_val.as_str() {
            serde_json::from_str(s).ok()?
        } else {
            args_val.clone()
        };
        let o = args["origin"].as_str()?.trim().to_string();
        let d = args["destination"].as_str()?.trim().to_string();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if o.eq_ignore_ascii_case(&d) {
            if let Some(po) = &self.last_origin {
                return Some((po.clone(), d, elapsed_ms));
            }
        }
        Some((o, d, elapsed_ms))
    }

    fn extract_pair(&self, text: &str) -> (String, String) {
        for sep in ["->", "→"] {
            if let Some((a, b)) = text.split_once(sep) {
                return (a.trim().to_string(), b.trim().to_string());
            }
        }
        let lower = text.to_lowercase();
        for (p1, p2) in [("dari ", " ke "), ("from ", " to "), ("di ", " ke "), ("di ", " mau ke ")] {
            if let Some(i1) = lower.find(p1) {
                let rest = &text[i1 + p1.len()..];
                let rest_l = rest.to_lowercase();
                if let Some(i2) = rest_l.find(p2) {
                    let o = rest[..i2].trim().trim_end_matches(',').to_string();
                    let d = rest[i2 + p2.len()..].trim().trim_end_matches('?').to_string();
                    return (o, clean_trailing_q(&d));
                }
            }
        }
        for p in ["going to ", "mau ke ", "to ", "ke "] {
            if let Some(i) = lower.find(p) {
                let d = clean_trailing_q(text[i + p.len()..].trim().trim_end_matches('?'));
                return (
                    self.live_fallback_origin(text).unwrap_or_default(),
                    d,
                );
            }
        }
        (self.live_fallback_origin(text).unwrap_or_default(), text.trim_end_matches('?').to_string())
    }
}

fn is_gps_origin(s: &str) -> bool {
    let t = s.trim();
    t.starts_with("@gps:") || t.starts_with("My Location")
}

fn is_prior_route_followup(text: &str) -> bool {
    let l = text.to_lowercase();
    [
        "how about",
        "what about",
        "kalo ke ",
        "kalau ke ",
        "gimana kalo",
        "gimana kalau",
        "dari situ",
        "from there",
        "instead",
        "ganti tujuan",
        "ganti ke ",
        "ubah ke ",
    ]
    .iter()
    .any(|k| l.contains(k))
}

fn has_explicit_new_route(text: &str) -> bool {
    if is_prior_route_followup(text) {
        return false;
    }
    let l = format!(" {} ", text.to_lowercase());
    let has_orig = l.contains(" dari ") || l.contains(" from ") || l.contains(" mulai ");
    let has_dest = l.contains(" ke ") || l.contains(" to ") || l.contains(" menuju ");
    (has_orig && has_dest) || text.contains("->") || text.contains('→')
}

fn gps_label(s: &str) -> &str {
    if let Some(rest) = s.strip_prefix("@gps:") {
        rest.split_once('|').map(|(_, l)| l.trim()).filter(|l| !l.is_empty()).unwrap_or("My Location")
    } else if let Some(inner) = s.strip_prefix("My Location (").and_then(|x| x.strip_suffix(')')) {
        let t = inner.trim();
        if t.is_empty() { "My Location" } else { t }
    } else {
        s
    }
}

/// Detect multi-stop chained trip requests in one message:
/// e.g. "Mau pergi dari pik terus ke velbak terus ke manggarai",
///      "dari layur ke senayan lalu ke blok m",
///      "ke velbak terus ke manggarai",
///      "from PIK 2 to Velbak then to Manggarai",
///      "pik -> velbak -> manggarai".
fn extract_multi_stops(text: &str) -> Option<(Vec<String>, bool)> {
    const HOP_SEPS: &[&str] = &[
        " habis itu ke ",
        " abis itu ke ",
        " setelah itu ke ",
        " abistu ke ",
        " terus ke ",
        " trus ke ",
        " lalu ke ",
        " lanjut ke ",
        " kemudian ke ",
        " mampir ke ",
        " and then to ",
        " after that to ",
        " then to ",
        " and then ",
        " -> ",
        " → ",
    ];

    let cleaned_ws: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut parts: Vec<String> = vec![cleaned_ws];
    let mut found_sep = false;
    loop {
        let mut next_parts = Vec::with_capacity(parts.len() + 1);
        let mut split_any = false;
        for part in parts {
            let low = part.to_lowercase();
            let mut best: Option<(usize, usize)> = None;
            for &sep in HOP_SEPS {
                if let Some(idx) = low.find(sep) {
                    if best.map(|(bi, _)| idx < bi).unwrap_or(true) {
                        best = Some((idx, sep.len()));
                    }
                }
            }
            if let Some((idx, slen)) = best {
                next_parts.push(part[..idx].trim().to_string());
                next_parts.push(part[idx + slen..].trim().to_string());
                split_any = true;
                found_sep = true;
            } else {
                next_parts.push(part);
            }
        }
        parts = next_parts;
        if !split_any {
            break;
        }
    }
    if !found_sep || parts.len() < 2 {
        return None;
    }

    let strip_leading_filler = |raw: &str| -> (String, bool) {
        let mut s = raw.trim().trim_matches(|c: char| c == '?' || c == '!' || c == '.' || c == ',').to_string();
        let mut explicit_origin = false;
        let orig_prefixes = [
            "aku mau pergi dari ",
            "saya mau pergi dari ",
            "gua mau pergi dari ",
            "gue mau pergi dari ",
            "mau pergi dari ",
            "mau jalan dari ",
            "mau berangkat dari ",
            "pergi dari ",
            "berangkat dari ",
            "gua di ",
            "gue di ",
            "aku di ",
            "saya di ",
            "lagi di ",
            "i want to go from ",
            "want to go from ",
            "go from ",
            "starting from ",
            "start from ",
            "dari ",
            "from ",
        ];
        let low = s.to_lowercase();
        for p in orig_prefixes {
            if let Some(idx) = low.find(p) {
                s = s[idx + p.len()..].trim().to_string();
                explicit_origin = true;
                break;
            }
        }
        if !explicit_origin {
            let dest_prefixes = [
                "aku mau ke ",
                "saya mau ke ",
                "gua mau ke ",
                "gue mau ke ",
                "mau pergi ke ",
                "mau ke ",
                "pergi ke ",
                "i want to go to ",
                "want to go to ",
                "go to ",
                "ke ",
                "to ",
            ];
            let low2 = s.to_lowercase();
            for p in dest_prefixes {
                if low2.starts_with(p) {
                    s = s[p.len()..].trim().to_string();
                    break;
                }
            }
        }
        (s, explicit_origin)
    };

    let strip_trailing_filters = |raw: &str| -> String {
        let mut s = raw.trim().trim_matches(|c: char| c == '?' || c == '!' || c == '.' || c == ',').to_string();
        let tails = [
            " bus only", " tj only", " brt aja", " bus aja", " tanpa kereta", " tanpa krl",
            " termurah", " paling murah", " lebih murah", " cheaper", " cheapest", " gimana", " naik apa",
        ];
        loop {
            let low = s.to_lowercase();
            let mut trimmed = false;
            for t in tails {
                if low.ends_with(t) {
                    s = s[..s.len() - t.len()].trim().to_string();
                    trimmed = true;
                }
            }
            if !trimmed {
                break;
            }
        }
        s
    };

    let (first_clean, mut has_explicit_origin) = strip_leading_filler(&parts[0]);
    let mut stops: Vec<String> = Vec::new();

    let first_low = first_clean.to_lowercase();
    let mut split_first = false;
    for mid in [" ke ", " to "] {
        if let Some(idx) = first_low.find(mid) {
            let a = strip_trailing_filters(&first_clean[..idx]);
            let b = strip_trailing_filters(&first_clean[idx + mid.len()..]);
            if !a.is_empty() && !b.is_empty() {
                stops.push(a);
                stops.push(b);
                has_explicit_origin = true;
                split_first = true;
                break;
            }
        }
    }
    if !split_first && !first_clean.is_empty() {
        stops.push(strip_trailing_filters(&first_clean));
    }

    for p in parts.iter().skip(1) {
        let mut item = p.trim().to_string();
        for pref in ["ke ", "to "] {
            if item.to_lowercase().starts_with(pref) {
                item = item[pref.len()..].trim().to_string();
            }
        }
        let item = strip_trailing_filters(&item);
        if !item.is_empty() {
            stops.push(item);
        }
    }

    if !has_explicit_origin && stops.len() >= 3 && (text.contains("->") || text.contains('→')) {
        has_explicit_origin = true;
    }

    if stops.len() >= 3 || (!has_explicit_origin && stops.len() >= 2) {
        Some((stops, has_explicit_origin))
    } else {
        None
    }
}

fn parse_qwen_tool_params(raw: &str) -> Option<HashMap<String, String>> {
    let mut map = HashMap::new();
    let mut cursor = raw;
    while let Some(p_start) = cursor.find("<parameter=") {
        let after = &cursor[p_start + "<parameter=".len()..];
        let Some(gt) = after.find('>') else { break };
        let key = after[..gt].trim().to_string();
        let val_start = &after[gt + 1..];
        let Some(end) = val_start.find("</parameter>") else { break };
        let val = val_start[..end].trim().to_string();
        map.insert(key, val);
        cursor = &val_start[end + "</parameter>".len()..];
    }
    if !map.is_empty() {
        return Some(map);
    }
    // Compact 1-line protocol (LoRA v4): `origin|destination[|W:wp1;wp2][|T:HH:MM][|B][|S]`
    let clean = raw
        .split("<|im_end|>")
        .next()
        .unwrap_or(raw)
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    if clean.contains('|') && !clean.starts_with('<') && !clean.starts_with('{') {
        let parts: Vec<&str> = clean.split('|').map(str::trim).collect();
        if parts.len() >= 2 && !parts[0].is_empty() && !parts[1].is_empty() {
            map.insert("origin".to_string(), parts[0].to_string());
            map.insert("destination".to_string(), parts[1].to_string());
            for flag in &parts[2..] {
                if let Some(w) = flag.strip_prefix("W:").or_else(|| flag.strip_prefix("w:")) {
                    let w_norm = w.trim().replace(';', "|");
                    if !w_norm.is_empty() {
                        map.insert("waypoints".to_string(), w_norm);
                    }
                } else if let Some(t) = flag.strip_prefix("T:").or_else(|| flag.strip_prefix("t:")) {
                    if t.contains(':') {
                        map.insert("time".to_string(), t.trim().to_string());
                    }
                } else if flag.eq_ignore_ascii_case("S") || flag.eq_ignore_ascii_case("seat") {
                    map.insert("prefer_seat".to_string(), "true".to_string());
                } else if flag.eq_ignore_ascii_case("B") || flag.eq_ignore_ascii_case("brt") {
                    map.insert("brt_only".to_string(), "true".to_string());
                }
            }
            return Some(map);
        }
    }
    if let (Some(a), Some(b)) = (raw.find('{'), raw.rfind('}')) {
        if a < b {
            if let Ok(v) = serde_json::from_str::<Value>(&raw[a..=b]) {
                let args = v.get("arguments").unwrap_or(&v);
                if let Some(obj) = args.as_object() {
                    for (k, val) in obj {
                        if let Some(s) = val.as_str() {
                            map.insert(k.clone(), s.to_string());
                        } else if let Some(b) = val.as_bool() {
                            map.insert(k.clone(), b.to_string());
                        }
                    }
                }
            }
        }
    }
    if map.is_empty() { None } else { Some(map) }
}

fn is_placeholder_place(s: &str) -> bool {
    let t = s.trim().to_lowercase();
    if t.is_empty() || t.len() <= 1 {
        return true;
    }
    matches!(
        t.as_str(),
        "value"
            | "origin"
            | "destination"
            | "place"
            | "none"
            | "null"
            | "n/a"
            | "na"
            | "unknown"
            | "unspecified"
            | "current location"
            | "my location"
            | "here"
            | "lokasi saya"
            | "posisi saya"
            | "disini"
            | "di sini"
            | "sekarang"
            | "saya"
            | "aku"
            | "gua"
            | "gue"
            | "..."
    )
}

fn looks_indonesian(text: &str) -> bool {
    let l = text.to_lowercase();
    ["dari ", " ke ", "naik ", "gimana", "kalo ", "mau ", "gua ", "aku ", "halte ", "rute lain", "termurah", "pulang"]
        .iter()
        .any(|k| l.contains(k))
}

fn clean_trailing_q(s: &str) -> String {
    let mut out = s.to_string();
    for tail in [
        " naik apa",
        " naik tj apa",
        " naik busway apa",
        " gimana",
        " ya",
        " dong",
        " please",
        " using transjakarta",
    ] {
        if let Some(idx) = out.to_lowercase().find(tail) {
            out.truncate(idx);
        }
    }
    out.trim().to_string()
}

fn format_detailed_reply(res: &RouteResponse, indonesian: bool, filters: &RouteFilters) -> String {
    if res.status != "ok" || res.options.is_empty() {
        return res.warning.clone().unwrap_or_else(|| {
            if indonesian {
                format!("Belum ada rute aktif dari {} ke {} jam {}.", res.origin, res.destination, res.query_time)
            } else {
                format!("No active route from {} to {} at {}.", res.origin, res.destination, res.query_time)
            }
        });
    }
    let opt = &res.options[0];
    let chain: Vec<&str> = opt.legs.iter().map(|l| l.route.as_str()).collect();
    let mut tags = Vec::new();
    if filters.cheaper { tags.push("Cheapest"); }
    if filters.bus_only { tags.push("Bus Only"); }
    if filters.prefer_seat { tags.push("Seat First"); }
    if filters.tariff_mode == jak_router::TariffMode::Tariff2027 && !jak_router::TariffMode::is_2027_cutover_reached() {
        tags.push("Sim 2027");
    } else if filters.tariff_mode == jak_router::TariffMode::Tariff2026 && jak_router::TariffMode::is_2027_cutover_reached() {
        tags.push("Tarif 2026");
    }
    if filters.reversed { tags.push("Reversed"); }
    if filters.alt_step > 0 { tags.push("Alternative"); }
    let tag_str = if tags.is_empty() { String::new() } else { format!(" [{}]", tags.join(" • ")) };

    let route_title = if res.waypoints.len() >= 3 {
        res.waypoints.join(" → ")
    } else {
        format!("{} → {}", res.origin, res.destination)
    };
    let warn_prefix = res
        .warning
        .as_deref()
        .map(|w| format!("{w}\n"))
        .unwrap_or_default();
    if indonesian {
        let hint = if res.options.len() > 1 {
            format!(" Pilih Opt 1–{} di bawah untuk ganti jalur di peta.", res.options.len())
        } else {
            String::new()
        };
        format!(
            "{}Rute {}{}: naik {} (est. ~{} menit, Rp {}, {}x transit).{}",
            warn_prefix,
            route_title,
            tag_str,
            chain.join(" → "),
            opt.est_total_min,
            opt.est_fare_idr,
            opt.transfers,
            hint
        )
    } else {
        let hint = if res.options.len() > 1 {
            format!(" Tap Opt 1–{} below to switch highlights on the map.", res.options.len())
        } else {
            String::new()
        };
        format!(
            "{}Route {}{}: take {} (~{} min, Rp {}, {}x transfer).{}",
            warn_prefix,
            route_title,
            tag_str,
            chain.join(" → "),
            opt.est_total_min,
            opt.est_fare_idr,
            opt.transfers,
            hint
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn test_multi_stop_chained_routes() {
        let db = Path::new("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/data/tj_offline.db");
        if !db.is_file() {
            return;
        }
        let router = TransitRouter::open(db).expect("load db");
        let mut a = LocalAssistant::new(None);
        a.gps_origin = Some("@gps:-6.0405,106.6928|Tokyo Riverside Selatan".to_string());

        let t1 = a.ask(&router, "Mau pergi dari pik terus ke velbak terus ke manggarai");
        let r1 = t1.route.as_ref().expect("route1");
        println!("Multi 1: {} | reply: {}", r1.status, t1.reply);
        assert_eq!(r1.status, "ok");
        assert_eq!(r1.waypoints.len(), 3);
        assert!(r1.options[0].transfers_detail.iter().any(|t| t.transfer_type == "waypoint"));

        // Reverse multi-stop!
        let mut rev = t1.filters.clone();
        rev.reversed = true;
        let t_rev = a.apply_filters(&router, rev, "Reverse");
        let r_rev = t_rev.route.as_ref().expect("rev");
        println!("Multi Rev: {} | waypoints={:?}", r_rev.status, r_rev.waypoints);
        assert_eq!(r_rev.status, "ok");
        assert_eq!(r_rev.waypoints.first(), r1.waypoints.last());
        assert_eq!(r_rev.waypoints.last(), r1.waypoints.first());

        // No explicit origin -> uses GPS!
        let mut a2 = LocalAssistant::new(None);
        a2.gps_origin = Some("@gps:-6.0405,106.6928|Tokyo Riverside Selatan".to_string());
        let t2 = a2.ask(&router, "Mau ke velbak terus ke manggarai");
        let r2 = t2.route.as_ref().expect("route2");
        println!("Multi GPS: {} | waypoints={:?} | reply: {}", r2.status, r2.waypoints, t2.reply);
        assert_eq!(r2.status, "ok");
        assert_eq!(r2.waypoints.len(), 3);
    }

    #[test]
    fn test_jabodetabek_suburbs() {
        let db = Path::new("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/data/tj_offline.db");
        if !db.is_file() {
            return;
        }
        let router = TransitRouter::open(db).expect("load db");
        let mut a = LocalAssistant::new(None);
        for q in [
            "dari pik2 ke pamulanh",
            "dari layur ke mangarai",
            "dari blokm ke gondangda",
            "dari pik2 ke lebak bulsu",
            "dari tokyo riverside selatan ke pamulang",
            "dari tokyo riverside selatan ke sawangan",
            "dari tokyo riverside selatan ke sentul",
            "dari tokyo riverside selatan ke aeon bsd",
            "dari tokyo riverside selatan ke summarecon bekasi",
            "dari tokyo riverside selatan ke margo city",
            "dari tokyo riverside selatan ke pondok cabe",
            "dari tokyo riverside selatan ke harapan indah",
            "dari tokyo riverside selatan ke ciledug",
            "dari halte layur ke pik 2",
        ] {
            let t = a.ask(&router, q);
            let r = t.route.as_ref().unwrap();
            let opt1 = r.options.first().map(|o| {
                let legs: Vec<String> = o.legs.iter().map(|l| format!("{}({}->{})", l.route, l.board_stop, l.alight_stop)).collect();
                let we = o.walk_end.as_ref().map(|w| format!(" + {:.1}km", w.walk_m as f64 / 1000.0)).unwrap_or_default();
                format!("{}m Rp{} | {}{}", o.est_total_min, o.est_fare_idr, legs.join(" -> "), we)
            }).unwrap_or_else(|| format!("FAILED: {:?}", r.warning));
            println!("{q:52} => [{}] {} -> {} | {opt1}", r.status, r.origin, r.destination);
            assert_eq!(r.status, "ok", "failed for {q}");
        }
    }

    #[test]
    fn test_real_other_route_and_filters() {
        let db = Path::new("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/data/tj_offline.db");
        if !db.is_file() {
            return;
        }
        let router = TransitRouter::open(db).expect("load db");
        let mut a = LocalAssistant::new(None);
        for pair in [
            "dari tokyo riverside selatan ke stasiun gondangdia",
            "dari tokyo riverside selatan ke poris plawad",
            "dari tokyo riverside selatan ke lebak bulus",
            "dari halte layur ke pik 2",
            "dari pik 2 ke mangga dua",
            "dari pik 2 ke kemang",
        ] {
            println!("\n=== QUERY: {pair} ===");
            let t0 = a.ask(&router, pair);
            print_turn("initial", &t0);
            let mut f = t0.filters.clone();
            f.alt_step = 1;
            let t1 = a.apply_filters(&router, f.clone(), "Other Route #1");
            print_turn("other #1", &t1);
            f.alt_step = 2;
            let t2 = a.apply_filters(&router, f.clone(), "Other Route #2");
            print_turn("other #2", &t2);
            let mut fc = RouteFilters::default();
            fc.cheaper = true;
            let tc = a.apply_filters(&router, fc, "Cheaper");
            print_turn("cheaper", &tc);
            let mut fb = RouteFilters::default();
            fb.bus_only = true;
            let tb = a.apply_filters(&router, fb, "Bus Only");
            print_turn("bus_only", &tb);
            let mut fr = RouteFilters::default();
            fr.reversed = true;
            let tr = a.apply_filters(&router, fr, "Reverse");
            print_turn("reverse", &tr);
        }
    }

    fn print_turn(label: &str, t: &AssistantTurn) {
        println!("  [{label}] {}", t.reply);
        if let Some(r) = &t.route {
            for (i, o) in r.options.iter().enumerate() {
                let legs: Vec<String> = o.legs.iter().map(|l| format!("{}({}->{})", l.route, l.board_stop, l.alight_stop)).collect();
                println!("    Opt {}: {} min | Rp {} | {}x | {}", i + 1, o.est_total_min, o.est_fare_idr, o.transfers, legs.join(" -> "));
            }
        }
    }

    #[test]
    #[ignore]
    fn eval_lora_v2_regression_and_multistop() {
        let db = Path::new("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/data/tj_offline.db");
        let gguf = std::env::var("JAK_EVAL_GGUF")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/finetune/tj-qwen35-0.8b-v2-Q4_K_M.gguf"));
        assert!(db.is_file(), "DB missing");
        assert!(gguf.is_file(), "GGUF missing: {}", gguf.display());

        let router = TransitRouter::open(db).expect("load db");
        let mut a = LocalAssistant::with_model(Some(gguf), None);
        assert!(a.ensure_loaded(), "Failed to load embedded GGUF!");

        println!("\n=== A. REGRESSION SUITE (Single-route, Follow-up, GPS, Typo, BRT-only) ===");
        let mut reg_pass = 0;
        let reg_cases: &[(&str, Option<&str>, &str, &str)] = &[
            ("dari halte layur ke pik 2", None, "layur", "pik 2"),
            ("from Blok M to Stasiun Manggarai", None, "blok m", "manggarai"),
            ("dari pik2 ke pamulanh", None, "pik 2", "pamulang"),
            ("Mau ke velbak", Some("@gps:-6.0405,106.6928|Tokyo Riverside Selatan"), "my location", "velbak"),
            ("dari pluit 1 ke mayestik", None, "pluit 1", "mayestik"),
            ("dari pulo gadung ke bandara soekarno hatta", None, "pulo gadung", "soekarno"),
        ];
        for (q, gps, exp_o, exp_d) in reg_cases {
            a.reset_conversation();
            a.gps_origin = gps.map(|s| s.to_string());
            let t = a.ask(&router, q);
            let ok = t.route.as_ref().is_some_and(|r| {
                r.status == "ok"
                    && r.waypoints.is_empty()
                    && r.origin.to_lowercase().contains(exp_o)
                    && r.destination.to_lowercase().contains(exp_d)
            });
            println!("  [{}] ({:.0}ms) {q} => {}", if ok { "PASS" } else { "FAIL" }, t.llm_ms, t.reply);
            if ok { reg_pass += 1; }
        }
        // Follow-up: change destination + reverse
        a.reset_conversation();
        a.gps_origin = None;
        let t_base = a.ask(&router, "dari shelter pik 2 ke halim perdana kusuma");
        let t_fu = a.ask(&router, "how about going to manggarai?");
        let fu_ok = t_fu.route.as_ref().is_some_and(|r| {
            r.status == "ok" && r.origin.to_lowercase().contains("pik 2") && r.destination.to_lowercase().contains("manggarai")
        });
        println!("  [{}] ({:.0}ms) follow-up 'how about going to manggarai?' => {}", if fu_ok { "PASS" } else { "FAIL" }, t_fu.llm_ms, t_fu.reply);
        if t_base.route.as_ref().is_some_and(|r| r.status == "ok") && fu_ok { reg_pass += 1; }
        let reg_total = reg_cases.len() + 1;

        println!("\n=== B. MULTI-STOP SUITE (Explicit, Implicit Narrative, Reordered EN, 4-Stop, GPS) ===");
        let mut multi_pass = 0;
        let multi_cases: &[(&str, Option<&str>, usize, &str)] = &[
            ("Mau pergi dari pik terus ke velbak terus ke manggarai", None, 3, "velbak"),
            ("Gua mau jemput temen di Senayan dulu dari PIK 2 baru pulang ke Manggarai", None, 3, "senayan"),
            ("Dari PIK pengen makan di Blok M, abis makan lanjut ke Kemang", None, 3, "blok m"),
            ("Stop by Grand Indonesia on the way from PIK 2 to Manggarai", None, 3, "grand indonesia"),
            ("I'm at Halte Layur, need to drop by Senayan before heading to Blok M", None, 3, "senayan"),
            ("Mau ke Blok M dari PIK 2 tapi mampir Senayan dulu ya", None, 3, "senayan"),
            ("Mau mampir Senayan dulu baru pulang ke Manggarai", Some("@gps:-6.0405,106.6928|Tokyo Riverside Selatan"), 3, "senayan"),
            ("dari pik 2 ke senayan lalu ke blok m terus ke manggarai", None, 4, "blok m"),
        ];
        for (q, gps, min_wps, must_mid) in multi_cases {
            a.reset_conversation();
            a.gps_origin = gps.map(|s| s.to_string());
            let t = a.ask(&router, q);
            let ok = t.route.as_ref().is_some_and(|r| {
                r.status == "ok"
                    && r.waypoints.len() >= *min_wps
                    && r.waypoints[1..r.waypoints.len() - 1]
                        .iter()
                        .any(|w| w.to_lowercase().contains(must_mid))
            });
            let wps_dbg = t.route.as_ref().map(|r| format!("{:?}", r.waypoints)).unwrap_or_default();
            println!("  [{}] ({:.0}ms) {q} => wps={wps_dbg}{}", if ok { "PASS" } else { "FAIL" }, t.llm_ms, if ok { String::new() } else { format!(" | reply={}", t.reply) });
            if ok { multi_pass += 1; }
        }
        println!("\nSUMMARY: Regression {reg_pass}/{reg_total} | Multi-stop {multi_pass}/{}", multi_cases.len());
        assert_eq!(reg_pass, reg_total, "Regression detected!");
        assert!(multi_pass >= multi_cases.len() - 1, "Too many multi-stop failures ({multi_pass}/{})", multi_cases.len());
    }

    #[test]
    #[ignore]
    fn eval_lora_v3_regression_multistop_and_seat() {
        let db = std::env::var("JAK_EVAL_DB")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/data/tj_offline.db"));
        let gguf = std::env::var("JAK_EVAL_GGUF")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/finetune/tj-qwen35-0.8b-v3-Q4_K_M.gguf"));
        assert!(db.is_file(), "DB missing: {}", db.display());
        assert!(gguf.exists(), "Model missing: {}", gguf.display());

        let router = TransitRouter::open(&db).expect("load db");
        let mut a = LocalAssistant::with_model(Some(gguf), None);
        assert!(a.ensure_loaded(), "Failed to load embedded GGUF!");

        println!("\n=== A. REGRESSION SUITE (Single-route, Follow-up, GPS, Typo) ===");
        let mut reg_pass = 0;
        let reg_cases: &[(&str, Option<&str>, &str, &str)] = &[
            ("dari halte layur ke pik 2", None, "layur", "pik 2"),
            ("from Blok M to Stasiun Manggarai", None, "blok m", "manggarai"),
            ("dari pik2 ke pamulanh", None, "pik 2", "pamulang"),
            ("Mau ke velbak", Some("@gps:-6.0405,106.6928|Tokyo Riverside Selatan"), "my location", "velbak"),
            ("dari pluit 1 ke mayestik", None, "pluit 1", "mayestik"),
            ("dari pulo gadung ke bandara soekarno hatta", None, "pulo gadung", "soekarno"),
            ("i am from tanjung duren, about to go to pik 2", None, "tanjung duren", "pik 2"),
        ];
        for (q, gps, exp_o, exp_d) in reg_cases {
            a.reset_conversation();
            a.gps_origin = gps.map(|s| s.to_string());
            let t = a.ask(&router, q);
            let ok = t.route.as_ref().is_some_and(|r| {
                r.status == "ok"
                    && r.waypoints.is_empty()
                    && r.origin.to_lowercase().contains(exp_o)
                    && r.destination.to_lowercase().contains(exp_d)
            });
            println!("  [{}] ({:.0}ms) {q} => {}", if ok { "PASS" } else { "FAIL" }, t.llm_ms, t.reply);
            if ok { reg_pass += 1; }
        }
        // Follow-up: change destination
        a.reset_conversation();
        a.gps_origin = None;
        let t_base = a.ask(&router, "dari shelter pik 2 ke halim perdana kusuma");
        let t_fu = a.ask(&router, "how about going to manggarai?");
        let fu_ok = t_fu.route.as_ref().is_some_and(|r| {
            r.status == "ok" && r.origin.to_lowercase().contains("pik 2") && r.destination.to_lowercase().contains("manggarai")
        });
        println!("  [{}] ({:.0}ms) follow-up 'how about going to manggarai?' => {}", if fu_ok { "PASS" } else { "FAIL" }, t_fu.llm_ms, t_fu.reply);
        if t_base.route.as_ref().is_some_and(|r| r.status == "ok") && fu_ok { reg_pass += 1; }
        let reg_total = reg_cases.len() + 1;

        println!("\n=== B. MULTI-STOP SUITE ===");
        let mut multi_pass = 0;
        let multi_cases: &[(&str, Option<&str>, usize, &str)] = &[
            ("Mau pergi dari pik terus ke velbak terus ke manggarai", None, 3, "velbak"),
            ("Gua mau jemput temen di Senayan dulu dari PIK 2 baru pulang ke Manggarai", None, 3, "senayan"),
            ("Dari PIK pengen makan di Blok M, abis makan lanjut ke Kemang", None, 3, "blok m"),
            ("Stop by Grand Indonesia on the way from PIK 2 to Manggarai", None, 3, "grand indonesia"),
            ("I'm at Halte Layur, need to drop by Senayan before heading to Blok M", None, 3, "senayan"),
            ("Mau ke Blok M dari PIK 2 tapi mampir Senayan dulu ya", None, 3, "senayan"),
            ("Mau mampir Senayan dulu baru pulang ke Manggarai", Some("@gps:-6.0405,106.6928|Tokyo Riverside Selatan"), 3, "senayan"),
            ("dari pik 2 ke senayan lalu ke blok m terus ke manggarai", None, 4, "blok m"),
        ];
        for (q, gps, min_wps, must_mid) in multi_cases {
            a.reset_conversation();
            a.gps_origin = gps.map(|s| s.to_string());
            let t = a.ask(&router, q);
            let ok = t.route.as_ref().is_some_and(|r| {
                r.status == "ok"
                    && r.waypoints.len() >= *min_wps
                    && r.waypoints[1..r.waypoints.len() - 1]
                        .iter()
                        .any(|w| w.to_lowercase().contains(must_mid))
            });
            let wps_dbg = t.route.as_ref().map(|r| format!("{:?}", r.waypoints)).unwrap_or_default();
            println!("  [{}] ({:.0}ms) {q} => wps={wps_dbg}{}", if ok { "PASS" } else { "FAIL" }, t.llm_ms, if ok { String::new() } else { format!(" | reply={}", t.reply) });
            if ok { multi_pass += 1; }
        }

        println!("\n=== C. SEAT-FIRST & PARALLEL FEEDER SUITE (v3 NEW!) ===");
        let mut seat_pass = 0;
        let seat_cases: &[(&str, Option<&str>, &str, &str)] = &[
            ("dari tanjung duren ke pik 2 biar dapet duduk", None, "tanjung duren", "pik 2"),
            ("dari halte layur ke pik 2 pengen dapet kursi, gapapa agak lama", None, "layur", "pik 2"),
            ("from tanjung duren to pik 2, prefer earlier transfer stop for a better chance to get a seat", None, "tanjung duren", "pik 2"),
            ("i am from tanjung duren, about to go to pik 2, sacrifice some time to get a seat", None, "tanjung duren", "pik 2"),
            ("mau ke pik 2 biar dapet duduk", Some("@gps:-6.1745,106.7897|Tanjung Duren Arah Timur"), "my location", "pik 2"),
            ("go to pik 2, prefer seat even if longer", Some("@gps:-6.1745,106.7897|Tanjung Duren Arah Timur"), "my location", "pik 2"),
        ];
        for (q, gps, exp_o, exp_d) in seat_cases {
            a.reset_conversation();
            a.gps_origin = gps.map(|s| s.to_string());
            let t = a.ask(&router, q);
            let t31_seq = t.route.as_ref().and_then(|r| {
                r.options.first().and_then(|o| o.legs.iter().find(|l| l.route == "T31").map(|l| l.board_stop_seq))
            });
            let ok = t.filters.prefer_seat
                && t.route.as_ref().is_some_and(|r| {
                    r.status == "ok"
                        && r.origin.to_lowercase().contains(exp_o)
                        && r.destination.to_lowercase().contains(exp_d)
                })
                && t31_seq.is_some_and(|s| s <= 2);
            println!(
                "  [{}] ({:.0}ms) seat={} T31_seq={:?} | {q} => {}",
                if ok { "PASS" } else { "FAIL" },
                t.llm_ms,
                t.filters.prefer_seat,
                t31_seq,
                t.reply
            );
            if ok { seat_pass += 1; }
        }
        // Seat-first follow-up turn
        a.reset_conversation();
        a.gps_origin = None;
        let t_n = a.ask(&router, "dari tanjung duren ke pik 2");
        let has_3f_9e = t_n.route.as_ref().is_some_and(|r| {
            r.options.iter().any(|o| {
                o.legs.iter().any(|l| {
                    l.route == "3F" || l.route == "9E" || l.alt_routes.iter().any(|x| x == "3F" || x == "9E")
                })
            })
        });
        let t_s = a.ask(&router, "kalo biar dapet duduk gimana?");
        let s_fu_seq = t_s.route.as_ref().and_then(|r| {
            r.options.first().and_then(|o| o.legs.iter().find(|l| l.route == "T31").map(|l| l.board_stop_seq))
        });
        let s_fu_ok = has_3f_9e && t_s.filters.prefer_seat && s_fu_seq.is_some_and(|s| s <= 2);
        println!(
            "  [{}] ({:.0}ms) follow-up seat: has_3f_9e={} seat={} T31_seq={:?} => {}",
            if s_fu_ok { "PASS" } else { "FAIL" },
            t_s.llm_ms,
            has_3f_9e,
            t_s.filters.prefer_seat,
            s_fu_seq,
            t_s.reply
        );
        if s_fu_ok { seat_pass += 1; }
        let seat_total = seat_cases.len() + 1;

        println!(
            "\nSUMMARY: Regression {reg_pass}/{reg_total} | Multi-stop {multi_pass}/{} | Seat-First {seat_pass}/{seat_total}",
            multi_cases.len()
        );
        assert_eq!(reg_pass, reg_total, "Regression detected!");
        assert!(multi_pass >= multi_cases.len() - 1, "Too many multi-stop failures");
        assert_eq!(seat_pass, seat_total, "Seat-first eval failure!");
    }

    #[test]
    fn test_gps_updates_without_clearing_chat() {
        let db = Path::new("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/data/tj_offline.db");
        if !db.is_file() {
            return;
        }
        let router = TransitRouter::open(db).expect("load db");
        let gguf = PathBuf::from("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/finetune/tj-qwen35-0.8b-Q4_K_M.gguf");
        let mut a = if gguf.is_file() {
            LocalAssistant::with_model(Some(gguf), None)
        } else {
            LocalAssistant::new(None)
        };

        // 1. User starts at PIK 2 (Tokyo Riverside Selatan) and asks implicit-origin query
        a.set_gps_origin("@gps:-6.0405,106.6928|Tokyo Riverside Selatan".to_string());
        let t1 = a.ask(&router, "Mau ke velbak");
        let r1 = t1.route.as_ref().expect("route 1");
        assert_eq!(r1.status, "ok");
        assert!(r1.origin.to_lowercase().contains("tokyo riverside"), "t1 origin={}", r1.origin);

        // 2. User moves to Tanjung Duren WITHOUT clearing chat and asks "Mau ke pik 2"
        a.set_gps_origin("@gps:-6.1745,106.7897|Tanjung Duren Arah Timur".to_string());
        let t2 = a.ask(&router, "Mau ke pik 2");
        let r2 = t2.route.as_ref().expect("route 2");
        println!("Turn 2 (GPS moved, no clear): {} -> {} | {}", r2.origin, r2.destination, t2.reply);
        assert_eq!(r2.status, "ok");
        assert!(
            r2.origin.to_lowercase().contains("tanjung duren"),
            "Expected live GPS Tanjung Duren, got stale origin: {}",
            r2.origin
        );

        // 3. Simulate app restart restoring persisted chat where origin lost @gps: prefix ("My Location (Tokyo Riverside Selatan)")
        a.last_origin = Some("My Location (Tokyo Riverside Selatan)".to_string());
        a.base_origin = Some("My Location (Tokyo Riverside Selatan)".to_string());
        a.last_destination = Some("Velbak".to_string());
        a.set_gps_origin("@gps:-6.1745,106.7897|Tanjung Duren Arah Timur".to_string());
        let t3 = a.ask(&router, "Mau ke pik 2");
        let r3 = t3.route.as_ref().expect("route 3");
        println!("Turn 3 (Restored My Location + live GPS): {} -> {}", r3.origin, r3.destination);
        assert_eq!(r3.status, "ok");
        assert!(
            r3.origin.to_lowercase().contains("tanjung duren"),
            "Expected restored GPS origin to refresh to Tanjung Duren, got: {}",
            r3.origin
        );

        // 4. Explicit prior route ("dari Blok M ke Kemang") + live GPS at Tanjung Duren:
        //    - explicit follow-up ("kalo ke manggarai?") keeps Blok M
        //    - fresh implicit query ("Mau ke pik 2") uses live GPS Tanjung Duren
        let t4a = a.ask(&router, "dari Blok M ke Kemang");
        assert_eq!(t4a.route.as_ref().unwrap().status, "ok");
        let t4b = a.ask(&router, "kalo ke manggarai?");
        let r4b = t4b.route.as_ref().expect("route 4b");
        println!("Turn 4b (explicit follow-up): {} -> {}", r4b.origin, r4b.destination);
        assert_eq!(r4b.status, "ok");
        assert!(r4b.origin.to_lowercase().contains("blok m"), "Follow-up should keep Blok M, got: {}", r4b.origin);

        let t4c = a.ask(&router, "Mau ke pik 2");
        let r4c = t4c.route.as_ref().expect("route 4c");
        println!("Turn 4c (fresh implicit query with live GPS): {} -> {}", r4c.origin, r4c.destination);
        assert_eq!(r4c.status, "ok");
        assert!(
            r4c.origin.to_lowercase().contains("tanjung duren"),
            "Fresh implicit query should use live GPS Tanjung Duren, got: {}",
            r4c.origin
        );
    }

    #[test]
    fn test_explicit_new_route_skips_prior_prompt() {
        let mut a = LocalAssistant::new(None);
        a.last_origin = Some("Tanjung Duren".to_string());
        a.last_destination = Some("PIK 2".to_string());

        // Brand-new explicit route / multi-stop must NOT leak prior route into system prompt
        let p_multi = a.build_qwen35_tool_prompt("Mau pergi dari pik terus ke velbak terus ke manggarai");
        assert!(!p_multi.contains("Prior route:"), "multi-stop leaked prior route:\n{p_multi}");

        let p_new = a.build_qwen35_tool_prompt("dari Blok M ke Kemang");
        assert!(!p_new.contains("Prior route:"), "new route leaked prior route:\n{p_new}");

        // True follow-ups MUST still receive Prior route context
        let p_follow = a.build_qwen35_tool_prompt("kalo ke manggarai?");
        assert!(p_follow.contains("Prior route: origin=\"Tanjung Duren\", destination=\"PIK 2\"."), "follow-up missing prior:\n{p_follow}");

        let p_seat = a.build_qwen35_tool_prompt("biar dapet duduk");
        assert!(p_seat.contains("Prior route: origin=\"Tanjung Duren\", destination=\"PIK 2\"."), "seat follow-up missing prior:\n{p_seat}");
    }

    #[test]
    fn test_instant_fallback_while_model_loading() {
        let db = Path::new("/home/debian/.gemini/antigravity-cli/scratch/jakoffline-rs/android/app/src/main/assets/tj_offline.db");
        if !db.is_file() {
            return;
        }
        let router = TransitRouter::open(db).expect("load db");
        let mut a = LocalAssistant::with_model(Some(PathBuf::from("/nonexistent/model.mlmodelc")), None);
        a.set_allow_lazy_load(false);
        a.set_model_loading(true);
        assert_eq!(a.engine_badge(), "Qwen3.5-0.8B • Loading");
        a.set_gps_origin("@gps:-6.1040,106.7400|Fresh Market PIK".to_string());
        let t0 = Instant::now();
        let turn = a.ask(&router, "Mau ke ratu plaza");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let r = turn.route.as_ref().expect("route while loading");
        assert_eq!(r.status, "ok");
        assert!(r.destination.to_lowercase().contains("ratu plaza"), "got dest={}", r.destination);
        assert_eq!(a.engine_badge(), "Qwen3.5-0.8B • Loading");
        assert!(elapsed_ms < 5000.0, "fallback took too long: {elapsed_ms:.1} ms");
    }

    #[test]
    #[ignore]
    fn probe_pasir_putih_and_ratu_plaza_llm() {
        let db = PathBuf::from("/home/debian/.gemini/antigravity-cli/scratch/jakoffline-rs/android/app/src/main/assets/tj_offline.db");
        let gguf = PathBuf::from("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/finetune/tj-qwen35-0.8b-v4-compact-Q4_K_M.gguf");
        let router = TransitRouter::open(&db).expect("load db");
        let mut a = LocalAssistant::with_model(Some(gguf), None);
        assert!(a.ensure_loaded(), "Failed to load embedded GGUF!");

        let cases = [
            "Mau ke pasir putih pik 2",
            "Mau ke pantai pasir putih pik 2",
            "Mau ke ratu plaza senayan",
            "Mau ke ratu plaza",
            "Mau ke aloha pik 2",
            "Mau ke menara syariah pik 2",
            "dari pik 2 ke ratu plaza senayan",
        ];
        for q in cases {
            a.reset_conversation();
            a.gps_origin = Some("@gps:-6.1080,106.7394|Buddha Tzu Chi".to_string());
            let ext = a.extract_via_embedded_llm(q);
            let turn = a.ask(&router, q);
            let resolved_d = turn.route.as_ref().map(|r| format!("{} -> {} ({})", r.origin, r.destination, r.status)).unwrap_or_else(|| turn.reply.clone());
            println!("QUERY: {q}");
            println!("  LLM_RAW: {:?}", ext.as_ref().map(|x| (&x.0, &x.1, &x.2)));
            println!("  RULE:    {:?}", a.extract_pair(q));
            println!("  ROUTE:   {resolved_d}");
        }
    }

    #[test]
    #[ignore]
    fn bench_modular_base_plus_lora() {
        let db = PathBuf::from("/home/debian/.gemini/antigravity-cli/scratch/jakoffline-rs/android/app/src/main/assets/tj_offline.db");
        let base_gguf = PathBuf::from("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/finetune/qwen35-0.8b-base-Q4_K_M.gguf");
        let merged_gguf = PathBuf::from("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/finetune/tj-qwen35-0.8b-v4-compact-Q4_K_M.gguf");
        let lora_gguf = PathBuf::from("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/finetune/jak_lora_v4.gguf");
        let _router = TransitRouter::open(&db).expect("load db");

        let cases = [
            ("dari Halte Layur ke PIK 2", "Halte Layur", "PIK 2"),
            ("Mau ke pasir putih pik 2", "Buddha Tzu Chi", "pasir putih"),
            ("Mau ke ratu plaza senayan", "Buddha Tzu Chi", "ratu plaza"),
            ("Mau ke treasury tower", "Buddha Tzu Chi", "treasury tower"),
            ("dari Blok M ke Manggarai", "Blok M", "Manggarai"),
            ("from Tanjung Duren to PIK 2 biar dapet duduk", "Tanjung Duren", "PIK 2"),
            ("dari PIK ke Blok M lewat Senayan", "PIK", "Blok M"),
            ("Mau ke Velbak jam 23:30", "Buddha Tzu Chi", "Velbak"),
        ];

        for (label, gguf_path) in [("MERGED_V4", &merged_gguf), ("BASE+LORA_V4", &base_gguf)] {
            let t_load = std::time::Instant::now();
            let mut a = LocalAssistant::with_model(Some(gguf_path.clone()), None);
            assert!(a.ensure_loaded(), "Failed to load {label}!");
            let load_ms = t_load.elapsed().as_millis();
            let mut times = Vec::new();
            let mut ok_count = 0usize;
            for (q, _eo, ed) in &cases {
                a.reset_conversation();
                a.gps_origin = Some("@gps:-6.1080,106.7394|Buddha Tzu Chi".to_string());
                let t0 = std::time::Instant::now();
                let ext = a.extract_via_embedded_llm(q);
                let dt = t0.elapsed().as_millis();
                times.push(dt);
                let pass = ext.as_ref().is_some_and(|x| {
                    let d = &x.1;
                    d.to_lowercase().contains(&ed.to_lowercase())
                        || ed.to_lowercase().contains(&d.to_lowercase())
                });
                if pass { ok_count += 1; }
                println!("[{label}] ({dt:4} ms) {q} => {:?} (pass={pass})", ext.as_ref().map(|x| (&x.0, &x.1, &x.2)));
            }
            let avg: u128 = times.iter().sum::<u128>() / times.len().max(1) as u128;
            println!("=== {label}: load={load_ms}ms avg={avg}ms pass={ok_count}/{} ===", cases.len());

            // Also verify live hot-reload of LoRA adapter without reloading the 505 MB base!
            if label == "BASE+LORA_V4" {
                let t_hr = std::time::Instant::now();
                let reloaded = a.embedded.as_mut().unwrap().reload_lora(&lora_gguf, None);
                println!("=== HOT_RELOAD_LORA: ok={reloaded} time={}ms ===", t_hr.elapsed().as_millis());
                assert!(reloaded, "Hot reload of LoRA failed!");
                a.reset_conversation();
                a.gps_origin = Some("@gps:-6.1080,106.7394|Buddha Tzu Chi".to_string());
                let ext = a.extract_via_embedded_llm("dari Blok M ke PIK 2");
                println!("=== POST_HOT_RELOAD: {:?} ===", ext);
                assert!(ext.is_some(), "Post-hot-reload extraction failed!");
            }
        }
    }
}
