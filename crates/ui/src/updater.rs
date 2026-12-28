//! Cross-platform Over-The-Air (OTA) Offline Transit Database updater.
//!
//! Periodically checks `db_manifest.json` from the rolling `db-latest` GitHub Release
//! on a user-configured interval (Off, 6h, 12h, 24h, 7d), downloads & verifies
//! `tj_offline.db.gz` (~3 MB) off-thread with SHA-256 + SQLite `TransitRouter::open`
//! validation, swaps atomically, and hot-reloads the app with zero restart required.
//! Gracefully stays quiet when offline.

use flate2::read::GzDecoder;
use jak_router::TransitRouter;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const DEFAULT_MANIFEST_URL: &str =
    "https://github.com/adiirfan/jakoffline-rs/releases/download/db-latest/db_manifest.json";

pub const DEFAULT_AI_MANIFEST_URL: &str =
    "https://github.com/adiirfan/jakoffline-rs/releases/download/ai-latest/ai_manifest.json";
pub const FALLBACK_AI_MANIFEST_URL: &str =
    "https://huggingface.co/sebekblessing/jakoffline-qwen3.5-0.8b/resolve/main/ai_manifest.json";

pub const BASE_MODEL_FILENAME: &str = "qwen35-0.8b-base-Q4_K_M.gguf";
pub const LORA_FILENAME: &str = "jak_lora.gguf";
pub const MEDUSA_FILENAME: &str = "jak_medusa_v4.bin";
pub const MODEL_FILENAME: &str = "tj-qwen35-0.8b-Q4_K_M.gguf";
pub const MODEL_EXPECTED_BYTES: u64 = 542_000_000;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AiInstalledState {
    pub adapter_version: String,
    pub base_sha256: String,
    pub lora_sha256: String,
    pub medusa_sha256: String,
    pub checked_epoch: u64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct AiComponentSpec {
    pub filename: String,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub gz_size: u64,
    pub sha256: String,
    pub url: String,
    #[serde(default)]
    pub fallback_url: String,
    #[serde(default)]
    pub gzipped: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct AiManifest {
    pub schema_version: u32,
    pub adapter_version: String,
    #[serde(default)]
    pub built_at_utc: String,
    pub base_gguf: AiComponentSpec,
    pub lora_gguf: AiComponentSpec,
    #[serde(default)]
    pub medusa_bin: Option<AiComponentSpec>,
}

pub fn load_ai_state(dest_dir: &Path) -> AiInstalledState {
    let p = dest_dir.join("ai_installed.json");
    std::fs::read_to_string(p)
        .ok()
        .and_then(|s| serde_json::from_str::<AiInstalledState>(&s).ok())
        .unwrap_or_default()
}

fn save_ai_state(dest_dir: &Path, state: &AiInstalledState) {
    let _ = std::fs::create_dir_all(dest_dir);
    let tmp = dest_dir.join("ai_installed.json.tmp");
    let dst = dest_dir.join("ai_installed.json");
    if let Ok(json) = serde_json::to_string_pretty(state) {
        if std::fs::write(&tmp, json).is_ok() {
            let _ = std::fs::rename(&tmp, &dst);
        }
    }
}

pub fn has_modular_ai_installed(dest_dir: &Path) -> bool {
    dest_dir.join(BASE_MODEL_FILENAME).is_file() && dest_dir.join(LORA_FILENAME).is_file()
}

pub fn has_any_ai_installed(dest_dir: &Path) -> bool {
    has_modular_ai_installed(dest_dir) || dest_dir.join(MODEL_FILENAME).is_file()
}

#[derive(Clone, Debug)]
pub enum ModelDownloadEvent {
    Stage(String),
    Progress { downloaded: u64, total: u64, stage: String },
    UpToDate { adapter_version: String },
    Finished {
        base_path: PathBuf,
        lora_path: PathBuf,
        medusa_path: Option<PathBuf>,
        adapter_version: String,
        incremental: bool,
    },
    Cancelled,
    Failed(String),
}

pub fn spawn_model_download(
    dest_dir: PathBuf,
    tx: Sender<ModelDownloadEvent>,
    cancel: Arc<AtomicBool>,
) {
    let _ = std::thread::Builder::new()
        .name("jak-model-dl".to_string())
        .spawn(move || {
            match run_modular_model_sync(&dest_dir, &tx, &cancel) {
                Ok(ev) => {
                    let _ = tx.send(ev);
                }
                Err(msg) if msg == "cancelled" => {
                    let _ = tx.send(ModelDownloadEvent::Cancelled);
                }
                Err(msg) => {
                    let _ = tx.send(ModelDownloadEvent::Failed(msg));
                }
            }
        });
}

fn fetch_ai_manifest(agent: &ureq::Agent) -> Result<AiManifest, String> {
    let mut urls: Vec<String> = Vec::new();
    if let Ok(u) = std::env::var("JAK_AI_MANIFEST_URL") {
        let t = u.trim();
        if !t.is_empty() {
            urls.push(t.to_string());
        }
    }
    urls.push(DEFAULT_AI_MANIFEST_URL.to_string());
    urls.push(FALLBACK_AI_MANIFEST_URL.to_string());

    let mut last_err = "Offline — cannot check AI updates".to_string();
    for url in &urls {
        if !allowed_url(url) {
            continue;
        }
        match agent.get(url).header("User-Agent", "JakOffline/1.0").call() {
            Ok(mut resp) => {
                let body = resp
                    .body_mut()
                    .read_to_string()
                    .map_err(|e| format!("AI manifest read error: {e}"))?;
                let m: AiManifest = serde_json::from_str(&body)
                    .map_err(|e| format!("Invalid AI manifest: {e}"))?;
                if m.schema_version != 1 {
                    return Err(format!("Unsupported AI manifest v{}", m.schema_version));
                }
                return Ok(m);
            }
            Err(e) => {
                eprintln!("[jak-ai-ota] manifest fetch error for {url}: {e}");
                last_err = "Check internet connection".to_string();
            }
        }
    }
    Err(last_err)
}

fn component_matches(
    path: &Path,
    expected_sha: &str,
    expected_size: u64,
    cached_sha: &str,
) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() || meta.len() < 1024 {
        return false;
    }
    if expected_size > 0 && meta.len() != expected_size {
        return false;
    }
    if !cached_sha.is_empty() && cached_sha.eq_ignore_ascii_case(expected_sha) {
        return true;
    }
    // Verify hash on disk once (for pre-populated or manually copied files)
    sha256_file(path)
        .map(|h| h.eq_ignore_ascii_case(expected_sha))
        .unwrap_or(false)
}

struct CountingReader<R> {
    inner: R,
    bytes: u64,
}

impl<R: Read> Read for CountingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.bytes += n as u64;
        Ok(n)
    }
}

fn download_component(
    agent: &ureq::Agent,
    spec: &AiComponentSpec,
    dest_path: &Path,
    expected_magic: Option<&[u8; 4]>,
    stage_label: &str,
    prev_done: u64,
    grand_total: u64,
    tx: &Sender<ModelDownloadEvent>,
    cancel: &AtomicBool,
) -> Result<u64, String> {
    let mut urls = Vec::new();
    if allowed_url(&spec.url) {
        urls.push(spec.url.clone());
    }
    if !spec.fallback_url.is_empty() && allowed_url(&spec.fallback_url) {
        urls.push(spec.fallback_url.clone());
    }
    if urls.is_empty() {
        return Err(format!("No valid download URL for {}", spec.filename));
    }

    let part_path = dest_path.with_extension("ota.part");
    let _ = std::fs::remove_file(&part_path);
    let mut last_err = format!("Failed to download {}", spec.filename);

    for url in &urls {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".to_string());
        }
        let mut resp = match agent.get(url).header("User-Agent", "JakOffline/1.0").call() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[jak-ai-ota] fetch error for {url}: {e}");
                last_err = "Download failed (check internet)".to_string();
                continue;
            }
        };
        let wire_len = resp
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or_else(|| if spec.gzipped && spec.gz_size > 0 { spec.gz_size } else { spec.size });
        let total = grand_total.max(prev_done + wire_len).max(1);

        let mut out_file =
            File::create(&part_path).map_err(|e| format!("Cannot create file: {e}"))?;
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 65536];
        let mut magic = [0u8; 4];
        let mut magic_got = 0usize;
        let mut raw_written: u64 = 0;
        let mut last_emit = Instant::now() - Duration::from_secs(1);
        let mut last_emit_bytes: u64 = 0;
        let _ = tx.send(ModelDownloadEvent::Progress {
            downloaded: prev_done,
            total,
            stage: stage_label.to_string(),
        });

        let mut stream_err: Option<String> = None;
        let wire_done: u64 = if spec.gzipped {
            let cr = CountingReader {
                inner: resp.body_mut().as_reader(),
                bytes: 0,
            };
            let mut dec = GzDecoder::new(cr);
            loop {
                if cancel.load(Ordering::Relaxed) {
                    stream_err = Some("cancelled".to_string());
                    break;
                }
                match dec.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if magic_got < 4 {
                            let take = (4 - magic_got).min(n);
                            magic[magic_got..magic_got + take].copy_from_slice(&buf[..take]);
                            magic_got += take;
                            if let Some(exp) = expected_magic {
                                if magic_got == 4 && &magic != exp {
                                    stream_err = Some(format!("Invalid file header for {}", spec.filename));
                                    break;
                                }
                            }
                        }
                        hasher.update(&buf[..n]);
                        if let Err(e) = out_file.write_all(&buf[..n]) {
                            stream_err = Some(format!("Disk write error: {e}"));
                            break;
                        }
                        raw_written += n as u64;
                        let wire_so_far = dec.get_ref().bytes;
                        if wire_so_far.saturating_sub(last_emit_bytes) >= 512 * 1024
                            || last_emit.elapsed() >= Duration::from_millis(250)
                        {
                            last_emit = Instant::now();
                            last_emit_bytes = wire_so_far;
                            let _ = tx.send(ModelDownloadEvent::Progress {
                                downloaded: prev_done + wire_so_far,
                                total,
                                stage: stage_label.to_string(),
                            });
                        }
                    }
                    Err(e) => {
                        stream_err = Some(format!("Decompress error: {e}"));
                        break;
                    }
                }
            }
            dec.get_ref().bytes
        } else {
            let mut reader = resp.body_mut().as_reader();
            loop {
                if cancel.load(Ordering::Relaxed) {
                    stream_err = Some("cancelled".to_string());
                    break;
                }
                match reader.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if magic_got < 4 {
                            let take = (4 - magic_got).min(n);
                            magic[magic_got..magic_got + take].copy_from_slice(&buf[..take]);
                            magic_got += take;
                            if let Some(exp) = expected_magic {
                                if magic_got == 4 && &magic != exp {
                                    stream_err = Some(format!("Invalid file header for {}", spec.filename));
                                    break;
                                }
                            }
                        }
                        hasher.update(&buf[..n]);
                        if let Err(e) = out_file.write_all(&buf[..n]) {
                            stream_err = Some(format!("Disk write error: {e}"));
                            break;
                        }
                        raw_written += n as u64;
                        if raw_written.saturating_sub(last_emit_bytes) >= 2 * 1024 * 1024
                            || last_emit.elapsed() >= Duration::from_millis(300)
                        {
                            last_emit = Instant::now();
                            last_emit_bytes = raw_written;
                            let _ = tx.send(ModelDownloadEvent::Progress {
                                downloaded: prev_done + raw_written,
                                total,
                                stage: stage_label.to_string(),
                            });
                        }
                    }
                    Err(e) => {
                        stream_err = Some(format!("Network error: {e}"));
                        break;
                    }
                }
            }
            raw_written
        };

        let _ = out_file.flush();
        drop(out_file);

        if let Some(err) = stream_err {
            let _ = std::fs::remove_file(&part_path);
            if err == "cancelled" {
                return Err(err);
            }
            last_err = err;
            continue;
        }
        let actual_sha = hasher.finalize_hex();
        if !spec.sha256.is_empty() && !actual_sha.eq_ignore_ascii_case(&spec.sha256) {
            let _ = std::fs::remove_file(&part_path);
            last_err = format!("Checksum mismatch for {}", spec.filename);
            continue;
        }
        if raw_written < 1024 {
            let _ = std::fs::remove_file(&part_path);
            last_err = format!("Incomplete download for {}", spec.filename);
            continue;
        }
        let _ = std::fs::remove_file(dest_path);
        std::fs::rename(&part_path, dest_path)
            .map_err(|e| format!("Failed to save {}: {e}", spec.filename))?;
        return Ok(wire_done.max(wire_len));
    }

    Err(last_err)
}

fn run_modular_model_sync(
    dest_dir: &Path,
    tx: &Sender<ModelDownloadEvent>,
    cancel: &AtomicBool,
) -> Result<ModelDownloadEvent, String> {
    std::fs::create_dir_all(dest_dir).map_err(|e| format!("Storage error: {e}"))?;
    let _ = tx.send(ModelDownloadEvent::Stage("Checking AI manifest…".to_string()));

    let cfg = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .max_redirects(10)
        .build();
    let agent: ureq::Agent = cfg.into();

    let manifest = fetch_ai_manifest(&agent)?;
    let mut state = load_ai_state(dest_dir);

    let base_path = dest_dir.join(BASE_MODEL_FILENAME);
    let lora_path = dest_dir.join(LORA_FILENAME);
    let medusa_path = dest_dir.join(MEDUSA_FILENAME);

    let need_base = !component_matches(
        &base_path,
        &manifest.base_gguf.sha256,
        manifest.base_gguf.size,
        &state.base_sha256,
    );
    let need_lora = !component_matches(
        &lora_path,
        &manifest.lora_gguf.sha256,
        manifest.lora_gguf.size,
        &state.lora_sha256,
    );
    let need_medusa = manifest.medusa_bin.as_ref().is_some_and(|m| {
        !component_matches(&medusa_path, &m.sha256, m.size, &state.medusa_sha256)
    });

    if !need_base && !need_lora && !need_medusa {
        state.adapter_version = manifest.adapter_version.clone();
        state.base_sha256 = manifest.base_gguf.sha256.clone();
        state.lora_sha256 = manifest.lora_gguf.sha256.clone();
        if let Some(m) = &manifest.medusa_bin {
            state.medusa_sha256 = m.sha256.clone();
        }
        state.checked_epoch = now_epoch();
        save_ai_state(dest_dir, &state);
        return Ok(ModelDownloadEvent::UpToDate {
            adapter_version: manifest.adapter_version,
        });
    }

    let wire_sz = |s: &AiComponentSpec| -> u64 {
        if s.gzipped && s.gz_size > 0 { s.gz_size } else { s.size }
    };
    let mut grand_total: u64 = 0;
    if need_base { grand_total += wire_sz(&manifest.base_gguf); }
    if need_lora { grand_total += wire_sz(&manifest.lora_gguf); }
    if need_medusa {
        if let Some(m) = &manifest.medusa_bin {
            grand_total += wire_sz(m);
        }
    }

    let incremental = !need_base;
    let mut done_bytes: u64 = 0;

    if need_base {
        done_bytes += download_component(
            &agent,
            &manifest.base_gguf,
            &base_path,
            Some(b"GGUF"),
            "Base model (1-time)",
            done_bytes,
            grand_total,
            tx,
            cancel,
        )?;
        state.base_sha256 = manifest.base_gguf.sha256.clone();
        save_ai_state(dest_dir, &state);
    }

    if need_lora {
        let lbl = format!("LoRA {} delta", manifest.adapter_version);
        done_bytes += download_component(
            &agent,
            &manifest.lora_gguf,
            &lora_path,
            Some(b"GGUF"),
            &lbl,
            done_bytes,
            grand_total,
            tx,
            cancel,
        )?;
        state.lora_sha256 = manifest.lora_gguf.sha256.clone();
        state.adapter_version = manifest.adapter_version.clone();
        save_ai_state(dest_dir, &state);
    }

    if need_medusa {
        if let Some(m) = &manifest.medusa_bin {
            done_bytes += download_component(
                &agent,
                m,
                &medusa_path,
                Some(b"JMED"),
                "Medusa head delta",
                done_bytes,
                grand_total,
                tx,
                cancel,
            )?;
            state.medusa_sha256 = m.sha256.clone();
            save_ai_state(dest_dir, &state);
        }
    }

    state.adapter_version = manifest.adapter_version.clone();
    state.checked_epoch = now_epoch();
    save_ai_state(dest_dir, &state);

    // Clean up legacy merged GGUF if user upgraded to modular Base+LoRA (saves 505 MB storage!)
    let legacy = dest_dir.join(MODEL_FILENAME);
    if legacy.is_file() && base_path.is_file() && lora_path.is_file() {
        let _ = std::fs::remove_file(&legacy);
    }

    let _ = tx.send(ModelDownloadEvent::Progress {
        downloaded: done_bytes.max(grand_total),
        total: done_bytes.max(grand_total).max(1),
        stage: "Done".to_string(),
    });

    Ok(ModelDownloadEvent::Finished {
        base_path,
        lora_path,
        medusa_path: medusa_path.is_file().then_some(medusa_path),
        adapter_version: manifest.adapter_version,
        incremental,
    })
}

/// Allowed auto-update check intervals in hours (0 = manual only).
pub const INTERVAL_OPTIONS: &[(u32, &str)] = &[
    (0, "Off"),
    (6, "6h"),
    (12, "12h"),
    (24, "24h"),
    (168, "7d"),
];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DbUpdatePrefs {
    pub interval_hours: u32,
    pub last_check_epoch: u64,
    pub installed_db_sha256: String,
    pub installed_built_at: String,
}

impl Default for DbUpdatePrefs {
    fn default() -> Self {
        Self {
            interval_hours: 24,
            last_check_epoch: 0,
            installed_db_sha256: String::new(),
            installed_built_at: String::new(),
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Debug, Deserialize)]
pub struct DbManifest {
    pub schema_version: u32,
    pub built_at_utc: String,
    pub db_sha256: String,
    #[serde(default)]
    pub db_size: u64,
    #[serde(default)]
    pub gz_size: u64,
    #[serde(default)]
    pub stops_count: usize,
    #[serde(default)]
    pub routes_count: usize,
    pub db_gz_url: String,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub enum DbUpdateEvent {
    Status(String),
    UpToDate {
        built_at: String,
        stops: usize,
        routes: usize,
        checked_epoch: u64,
        db_sha256: String,
    },
    Updated {
        db_path: PathBuf,
        built_at: String,
        stops: usize,
        routes: usize,
        checked_epoch: u64,
        db_sha256: String,
    },
    Failed {
        message: String,
        silent: bool,
    },
}

pub fn now_epoch() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn interval_label(hours: u32) -> &'static str {
    for &(h, lbl) in INTERVAL_OPTIONS {
        if h == hours {
            return lbl;
        }
    }
    "24h"
}

pub fn manifest_url() -> String {
    if let Ok(url) = std::env::var("JAK_DB_MANIFEST_URL") {
        let t = url.trim();
        if !t.is_empty() {
            return t.to_string();
        }
    }
    DEFAULT_MANIFEST_URL.to_string()
}

pub fn load_prefs(storage_dir: &Path) -> DbUpdatePrefs {
    let path = storage_dir.join("db_update_prefs.json");
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str::<DbUpdatePrefs>(&s).ok())
        .unwrap_or_default()
}

pub fn save_prefs(storage_dir: &Path, prefs: &DbUpdatePrefs) {
    let _ = std::fs::create_dir_all(storage_dir);
    let tmp = storage_dir.join("db_update_prefs.json.tmp");
    let dst = storage_dir.join("db_update_prefs.json");
    if let Ok(json) = serde_json::to_string_pretty(prefs) {
        if std::fs::write(&tmp, json).is_ok() {
            let _ = std::fs::rename(&tmp, &dst);
        }
    }
}

pub fn is_update_due(prefs: &DbUpdatePrefs) -> bool {
    if prefs.interval_hours == 0 {
        return false;
    }
    let now = now_epoch();
    let due_secs = prefs.interval_hours as u64 * 3600;
    now.saturating_sub(prefs.last_check_epoch) >= due_secs
}

pub fn format_age(last_epoch: u64) -> String {
    if last_epoch == 0 {
        return "Never checked".to_string();
    }
    let diff = now_epoch().saturating_sub(last_epoch);
    if diff < 60 {
        "Just now".to_string()
    } else if diff < 3600 {
        format!("{}m ago", diff / 60)
    } else if diff < 86400 {
        format!("{}h ago", diff / 3600)
    } else {
        format!("{}d ago", diff / 86400)
    }
}

/// Spawn a non-blocking background OTA check/download worker.
/// Never touches the active DB until checksum + SQLite `TransitRouter::open` succeed, then swaps atomically.
pub fn spawn_db_update_check(
    active_db_path: PathBuf,
    target_db_path: PathBuf,
    known_sha256: String,
    silent: bool,
    tx: Sender<DbUpdateEvent>,
) {
    let url = manifest_url();
    let _ = std::thread::Builder::new()
        .name("jak-db-updater".to_string())
        .spawn(move || {
            let _ = tx.send(DbUpdateEvent::Status("Checking for updates…".to_string()));
            match run_update(&url, &active_db_path, &target_db_path, &known_sha256, &tx) {
                Ok(ev) => {
                    let _ = tx.send(ev);
                }
                Err(msg) => {
                    let _ = tx.send(DbUpdateEvent::Failed { message: msg, silent });
                }
            }
        });
}

fn allowed_url(url: &str) -> bool {
    url.starts_with("https://")
        || url.starts_with("http://127.0.0.1")
        || url.starts_with("http://localhost")
}

fn run_update(
    manifest_url: &str,
    active_db_path: &Path,
    target_db_path: &Path,
    known_sha256: &str,
    tx: &Sender<DbUpdateEvent>,
) -> Result<DbUpdateEvent, String> {
    if !allowed_url(manifest_url) {
        return Err("Invalid update URL".to_string());
    }
    let cfg = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(10)))
        .timeout_global(Some(Duration::from_secs(60)))
        .build();
    let agent: ureq::Agent = cfg.into();

    let mut resp = agent
        .get(manifest_url)
        .header("User-Agent", "JakOffline/1.0")
        .call()
        .map_err(|e| {
            eprintln!("[jak-db] manifest fetch error: {e}");
            "Offline — using local DB".to_string()
        })?;

    let body = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("Manifest read error: {e}"))?;
    let manifest: DbManifest =
        serde_json::from_str(&body).map_err(|e| format!("Invalid manifest: {e}"))?;

    if manifest.schema_version != 1 {
        return Err(format!("Unsupported DB schema v{}", manifest.schema_version));
    }
    if !allowed_url(&manifest.db_gz_url) {
        return Err("Invalid DB download URL".to_string());
    }

    let local_sha = if !known_sha256.is_empty() {
        known_sha256.to_string()
    } else if active_db_path.is_file() {
        sha256_file(active_db_path).unwrap_or_default()
    } else {
        String::new()
    };

    let checked_epoch = now_epoch();
    if !local_sha.is_empty() && local_sha.eq_ignore_ascii_case(&manifest.db_sha256) {
        return Ok(DbUpdateEvent::UpToDate {
            built_at: manifest.built_at_utc,
            stops: manifest.stops_count,
            routes: manifest.routes_count,
            checked_epoch,
            db_sha256: local_sha,
        });
    }

    let mb = if manifest.gz_size > 0 {
        format!("{:.1} MB", manifest.gz_size as f64 / 1_000_000.0)
    } else {
        "database".to_string()
    };
    let _ = tx.send(DbUpdateEvent::Status(format!("Downloading {mb}…")));

    let mut dl = agent
        .get(&manifest.db_gz_url)
        .header("User-Agent", "JakOffline/1.0")
        .call()
        .map_err(|_| "Download failed (offline?)".to_string())?;

    if let Some(parent) = target_db_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let tmp_path = target_db_path.with_extension("db.ota.tmp");
    let _ = std::fs::remove_file(&tmp_path);

    let mut out_file =
        File::create(&tmp_path).map_err(|e| format!("Cannot create temp DB: {e}"))?;
    let mut decoder = GzDecoder::new(dl.body_mut().as_reader());
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    let mut total_bytes: u64 = 0;

    loop {
        let n = decoder
            .read(&mut buf)
            .map_err(|e| format!("Decompress error: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        out_file
            .write_all(&buf[..n])
            .map_err(|e| format!("Write error: {e}"))?;
        total_bytes += n as u64;
        if total_bytes > 120_000_000 {
            let _ = std::fs::remove_file(&tmp_path);
            return Err("Downloaded DB exceeded size limit".to_string());
        }
    }
    out_file.flush().map_err(|e| format!("Flush error: {e}"))?;
    drop(out_file);

    let actual_sha = hasher.finalize_hex();
    if !actual_sha.eq_ignore_ascii_case(&manifest.db_sha256) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err("Checksum mismatch — kept local DB".to_string());
    }

    let _ = tx.send(DbUpdateEvent::Status("Verifying database…".to_string()));
    match TransitRouter::open(&tmp_path) {
        Ok(r) if r.stops.len() >= 1000 && r.routes.len() >= 50 => {}
        Ok(_) => {
            let _ = std::fs::remove_file(&tmp_path);
            return Err("Invalid DB contents — kept local DB".to_string());
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(format!("DB verification failed: {e}"));
        }
    }

    std::fs::rename(&tmp_path, target_db_path)
        .map_err(|e| format!("Swap failed: {e}"))?;

    Ok(DbUpdateEvent::Updated {
        db_path: target_db_path.to_path_buf(),
        built_at: manifest.built_at_utc,
        stops: manifest.stops_count,
        routes: manifest.routes_count,
        checked_epoch,
        db_sha256: actual_sha,
    })
}

pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

// --- Zero-dependency FIPS 180-4 SHA-256 ---

struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([block[i * 4], block[i * 4 + 1], block[i * 4 + 2], block[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(Self::K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, val) in self.h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(val);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(&data[..64]);
            self.compress(&blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize_hex(mut self) -> String {
        let bits = self.total_bits;
        let mut pad = [0u8; 128];
        pad[0] = 0x80;
        let rem = self.buf_len;
        let pad_len = if rem < 56 { 56 - rem } else { 120 - rem };
        pad[pad_len..pad_len + 8].copy_from_slice(&bits.to_be_bytes());
        self.update(&pad[..pad_len + 8]);
        let mut out = String::with_capacity(64);
        for word in self.h {
            use std::fmt::Write;
            let _ = write!(&mut out, "{word:08x}");
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256_known_vectors() {
        let mut h = Sha256::new();
        h.update(b"");
        assert_eq!(
            h.finalize_hex(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let mut h2 = Sha256::new();
        h2.update(b"abc");
        assert_eq!(
            h2.finalize_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
