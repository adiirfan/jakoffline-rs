//! Pure-Rust offline Jakarta multi-modal transit router (TransJakarta, Mikrotrans,
//! MRT Jakarta, LRT Jakarta, LRT Jabodebek, KRL Commuter Line, KA Bandara).
//!
//! Reads the compiled `tj_offline.db` SQLite database and runs 2-pass RAPTOR in < 10 ms.

use rusqlite::{Connection, OpenFlags};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub const TAPOUT_TERMINAL_NAMES: &[&str] = &[
    "blok m",
    "blok m jalur 2",
    "blok m jalur 3",
    "blok m jalur 4",
    "blok m jalur 5",
    "blok m jalur 6",
];

const GENERIC_PREFIXES: &[&str] = &[
    "halte busway ",
    "halte tj ",
    "halte ",
    "stasiun ",
    "st. ",
    "st ",
    "terminal ",
    "busway ",
    "tj ",
    "dekat ",
    "deket ",
    "sekitar ",
    "area ",
    "di ",
    "ke ",
    "dari ",
];

const TRANSFER_PENALTY_SEC: f64 = 360.0;
const MAX_WAIT_PEN_SEC: f64 = 900.0;

pub fn haversine_m(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let r = 6_371_000.0;
    let p1 = lat1.to_radians();
    let p2 = lat2.to_radians();
    let dp = (lat2 - lat1).to_radians();
    let dl = (lon2 - lon1).to_radians();
    let a = (dp * 0.5).sin().powi(2) + p1.cos() * p2.cos() * (dl * 0.5).sin().powi(2);
    2.0 * r * a.sqrt().atan2((1.0 - a).max(0.0).sqrt())
}

fn damerau_levenshtein_bounded(a: &str, b: &str, max_d: usize) -> usize {
    let ab: Vec<char> = a.chars().collect();
    let bb: Vec<char> = b.chars().collect();
    let (m, n) = (ab.len(), bb.len());
    if m.abs_diff(n) > max_d {
        return max_d + 1;
    }
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut prev2 = vec![0usize; n + 1];
    let mut prev1: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        let mut row_min = curr[0];
        for j in 1..=n {
            let cost = usize::from(ab[i - 1] != bb[j - 1]);
            let mut val = (prev1[j] + 1).min(curr[j - 1] + 1).min(prev1[j - 1] + cost);
            if i > 1 && j > 1 && ab[i - 1] == bb[j - 2] && ab[i - 2] == bb[j - 1] {
                val = val.min(prev2[j - 2] + 1);
            }
            curr[j] = val;
            row_min = row_min.min(val);
        }
        if row_min > max_d {
            return max_d + 1;
        }
        std::mem::swap(&mut prev2, &mut prev1);
        std::mem::swap(&mut prev1, &mut curr);
    }
    prev1[n]
}

fn collapse_spaces(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

pub fn normalize_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last_space = true;
    for ch in text.trim().to_lowercase().chars() {
        if ch.is_alphanumeric() || ch == '.' || ch == '&' || ch == '-' {
            out.push(ch);
            last_space = false;
        } else if !last_space {
            out.push(' ');
            last_space = true;
        }
    }
    out.trim().to_string()
}

pub fn strip_generic_prefix(norm: &str) -> String {
    let mut s = norm.to_string();
    loop {
        let mut changed = false;
        for &p in GENERIC_PREFIXES {
            if s.starts_with(p) && s.len() > p.len() {
                s = s[p.len()..].trim().to_string();
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    s
}

pub fn extract_mode_pref(text: &str) -> (String, Option<&'static str>) {
    let mut s = text.trim().to_lowercase();
    let mut pref = None;
    for kw in ["non-brt", "non brt", "nonbrt", "plang", "pengumpan", "feeder", "mikrotrans", "jaklingko"] {
        if s.contains(kw) {
            pref = Some("non_brt");
            s = s.replace(kw, " ");
        }
    }
    if pref.is_none() {
        for kw in ["halte brt", " brt", "brt "] {
            if s.contains(kw) {
                pref = Some("brt");
                s = s.replace(kw, " ");
            }
        }
    }
    (normalize_text(&s), pref)
}

fn category_penalty_sec(cat: &str) -> f64 {
    match cat {
        "MRT Jakarta" => -60.0,
        "LRT Jakarta" | "LRT Jabodebek" | "BRT" => 0.0,
        "KRL Commuter Line" => 30.0,
        "Angkutan Umum Integrasi" => 90.0,
        "Transjabodetabek" | "Rusun" => 120.0,
        "Mikrotrans" => 180.0,
        "KA Bandara" | "Royaltrans" => 900.0,
        "Bus Wisata" => 1200.0,
        _ => 120.0,
    }
}

pub fn stop_type_label(mode: &str, is_brt: bool) -> &'static str {
    match mode {
        "mrt" => "MRT",
        "lrt_j" => "LRT Jakarta",
        "lrt_jb" => "LRT Jabodebek",
        "krl" => "KRL",
        "ka_bandara" => "KA Bandara",
        _ => {
            if is_brt {
                "BRT"
            } else {
                "non-BRT"
            }
        }
    }
}

/// Official effective timestamp for the new DKI Jakarta / JakLingko 2027 tariff policy:
/// 2 January 2027 00:00:00 WIB (2027-01-01T17:00:00Z).
pub const JAN_2_2027_WIB_UNIX_SEC: i64 = 1_798_822_800;

/// Tariff policy selector: automatic date cutover on 2 Jan 2027, legacy 2026, or interactive 2027 simulation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TariffMode {
    /// Automatically uses 2026 fares before 2 Jan 2027 00:00 WIB, and 2027 fares on/after 2 Jan 2027.
    #[default]
    Auto,
    /// Legacy 2026 TransJakarta / JakLingko tariff (Rp 3,500 BRT/Non-BRT, Rp 0 Mikrotrans).
    Tariff2026,
    /// New 2 January 2027 TransJakarta / JakLingko tariff simulation (Rp 2k Mikro, Rp 5k TJ 3h cap, Rp 10k Transjabodetabek / Multimodal Rp 2,500 + 250/km cap Rp 10k).
    Tariff2027,
}

impl TariffMode {
    pub fn is_2027_cutover_reached() -> bool {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        now >= JAN_2_2027_WIB_UNIX_SEC
    }

    pub fn is_2027_effective(self) -> bool {
        match self {
            Self::Tariff2026 => false,
            Self::Tariff2027 => true,
            Self::Auto => Self::is_2027_cutover_reached(),
        }
    }
}

/// Official 2 January 2027 JakLingko / TransJakarta fare breakdown (exact parity with jaklingkoindonesia.co.id/simulasi-tarif).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Tariff2027Summary {
    pub net_fare_idr: i64,
    pub normal_fare_idr: i64,
    pub tap_out_total_idr: i64,
    pub cashback_idr: i64,
    pub savings_idr: i64,
    pub total_km: i32,
    pub scheme_label: String,
    pub breakdown_note: String,
}

fn fmt_idr_dot(amount: i64) -> String {
    let neg = amount < 0;
    let s = amount.abs().to_string();
    let mut out = String::new();
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push('.');
        }
        out.push(ch);
    }
    let rev: String = out.chars().rev().collect();
    if neg { format!("-Rp {rev}") } else { format!("Rp {rev}") }
}

/// Classify a TransJakarta leg under the official 2 Jan 2027 tariff catalog.
/// Returns `(single_fare_idr, is_eligible_for_jaklingko_cap, label)`.
pub fn tj_2027_tier(route_short: &str, category: &str) -> (i64, bool, &'static str) {
    let r = route_short.trim().to_ascii_uppercase();
    // Bus Wisata (free, non-integrated)
    if r.starts_with("BW") || category.eq_ignore_ascii_case("Bus Wisata") {
        return (0, false, "Bus Wisata");
    }
    // Transbandara (non-integrated)
    if r == "SH1" {
        return (5_000, false, "Transbandara");
    }
    if r == "SH2" || r.starts_with("SH") {
        return (15_000, false, "Transbandara");
    }
    // Royaltrans (non-integrated)
    if matches!(r.as_str(), "S14" | "S14R") {
        return (35_000, false, "Royaltrans");
    }
    if matches!(
        r.as_str(),
        "1K" | "1T" | "6P" | "B13" | "B14" | "D31" | "D32" | "S12" | "S12R" | "S31" | "S31R"
    ) || category.eq_ignore_ascii_case("Royaltrans")
    {
        return (20_000, false, "Royaltrans");
    }
    // Mikrotrans / JakLingko (Rp 2,000, eligible for 3h Intramoda & Multimoda!)
    if r.starts_with("JAK.") || r.starts_with("JAK ") || category.eq_ignore_ascii_case("Mikrotrans") {
        return (2_000, true, "Mikrotrans");
    }
    // Reclassified to Non-BRT Dalam Kota (Rp 5,000) effective 1-2 Jan 2027 (Dishub DKI e-0324/2026):
    // S21 -> 1X (Ciputat - CSW), S22 -> 7X (Ciputat - Kampung Rambutan), D21 -> 8P (UI - Lebak Bulus).
    if matches!(r.as_str(), "1X" | "7X" | "8P" | "S21" | "S22" | "D21") {
        return (5_000, true, "TJ Non-BRT");
    }
    // Transjabodetabek (Rp 10,000, eligible for 3h Intramoda & Multimoda!)
    if matches!(
        r.as_str(),
        "B11" | "B21" | "B25" | "B41" | "B51" | "D11" | "D41"
            | "P11" | "S11" | "S61" | "T11" | "T12" | "T31"
    ) || category.eq_ignore_ascii_case("Transjabodetabek")
    {
        return (10_000, true, "Transjabodetabek");
    }
    // TransJakarta BRT & Non-BRT / Metrotrans / Integrasi (Rp 5,000, eligible!)
    (5_000, true, if category == "BRT" { "TJ BRT" } else { "TJ Non-BRT" })
}

fn polyline_km(coords: &[[f64; 2]], board: [f64; 2], alight: [f64; 2]) -> f64 {
    if coords.len() >= 2 {
        let mut total_m = 0.0;
        for w in coords.windows(2) {
            total_m += haversine_m(w[0][1], w[0][0], w[1][1], w[1][0]);
        }
        if total_m > 10.0 {
            return total_m / 1000.0;
        }
    }
    haversine_m(board[1], board[0], alight[1], alight[0]) * 1.15 / 1000.0
}

/// Official 2 January 2027 JakLingko & TransJakarta fare simulator (exact parity with
/// `calculateSimulation()` at https://jaklingkoindonesia.co.id/simulasi-tarif).
pub fn compute_tariff_2027(legs: &[RouteLeg]) -> Tariff2027Summary {
    struct Journey {
        operators: HashSet<&'static str>,
        max_tj_tier: i64,
        eligible_legs: usize,
        total_km: f64,
        paid_so_far: i64,
        cashback: i64,
        last_op: &'static str,
    }

    let mut journeys: Vec<Journey> = Vec::new();
    let mut normal_total = 0i64;
    let mut excluded_total = 0i64;
    let mut has_non_jaklingko_rail = false;
    let mut has_excluded_tj = false;
    let mut total_eligible_km = 0.0f64;

    for leg in legs {
        let km = if leg.dist_km > 0.01 {
            leg.dist_km
        } else {
            polyline_km(&leg.coords, leg.board_coord, leg.alight_coord)
        };
        let (op, single_fare, eligible) = match leg.mode.as_str() {
            "tj" => {
                let (f, el, _) = tj_2027_tier(&leg.route, &leg.category);
                if !el {
                    has_excluded_tj = true;
                }
                ("tj", f, el)
            }
            "mrt" => ("mrt", estimate_rail_fare("mrt", leg.num_stops, km), true),
            "lrt_j" => ("lrt", 5_000, true),
            other => {
                has_non_jaklingko_rail = true;
                (
                    "other",
                    estimate_rail_fare(other, leg.num_stops, km),
                    false,
                )
            }
        };

        normal_total += single_fare;
        if !eligible {
            excluded_total += single_fare;
            continue;
        }

        let need_new_journey = match journeys.last() {
            None => true,
            Some(prev) => prev.last_op == op && (op == "mrt" || op == "lrt"),
        };
        if need_new_journey {
            journeys.push(Journey {
                operators: HashSet::new(),
                max_tj_tier: 0,
                eligible_legs: 0,
                total_km: 0.0,
                paid_so_far: 0,
                cashback: 0,
                last_op: op,
            });
        }

        let j = journeys.last_mut().unwrap();
        j.eligible_legs += 1;
        j.operators.insert(op);
        j.last_op = op;
        j.total_km += km;
        total_eligible_km += km;
        if op == "tj" && single_fare > j.max_tj_tier {
            j.max_tj_tier = single_fare;
        }

        if j.operators.len() == 1 {
            if op == "tj" {
                let tap = (j.max_tj_tier - j.paid_so_far).max(0);
                j.paid_so_far += tap;
            } else {
                j.paid_so_far += single_fare;
            }
        } else {
            let km_int = j.total_km.round().max(1.0) as i64;
            let integrated = (2_500 + km_int * 250).min(10_000);
            let net_paid = j.paid_so_far - j.cashback;
            if integrated > net_paid {
                let tap = integrated - net_paid;
                j.paid_so_far += tap;
            } else {
                j.cashback = (j.paid_so_far - integrated).max(0);
            }
        }
    }

    let mut tap_out_total = excluded_total;
    let mut cashback_total = 0i64;
    let mut has_multimodal = false;
    let mut has_intramoda = false;
    let mut max_tj_cap = 0i64;
    for j in &journeys {
        tap_out_total += j.paid_so_far;
        cashback_total += j.cashback;
        if j.operators.len() >= 2 {
            has_multimodal = true;
        } else if j.operators.contains("tj") && j.eligible_legs >= 2 {
            has_intramoda = true;
            max_tj_cap = max_tj_cap.max(j.max_tj_tier);
        }
    }

    let net_fare = (tap_out_total - cashback_total).max(0);
    let savings = (normal_total - net_fare).max(0);
    let total_km_i = total_eligible_km.round() as i32;

    let scheme_label = if has_multimodal && has_intramoda {
        "Integrasi & Intramoda".to_string()
    } else if has_multimodal {
        "Integrasi Multimoda".to_string()
    } else if has_intramoda {
        "Intramoda TJ (3 Jam)".to_string()
    } else if journeys.is_empty() && excluded_total > 0 {
        "Tarif Reguler Terpisah".to_string()
    } else {
        "Single Moda".to_string()
    };

    let mut parts: Vec<String> = Vec::new();
    if has_multimodal {
        let km_int = total_km_i.max(1) as i64;
        let integ = (2_500 + km_int * 250).min(10_000);
        if integ >= 10_000 {
            parts.push(format!("Multimoda {km_int} km (cap Rp 10.000 / 3 jam)"));
        } else {
            parts.push(format!("Multimoda {km_int} km: Rp 2.500 + {km_int}×250 = {}", fmt_idr_dot(integ)));
        }
        if cashback_total > 0 {
            parts.push(format!("Cashback {}", fmt_idr_dot(cashback_total)));
        }
    } else if has_intramoda {
        parts.push(format!("Intramoda TJ 3 jam (cap {})", fmt_idr_dot(max_tj_cap)));
    } else if let Some(l0) = legs.first() {
        if l0.mode == "tj" {
            let (f, _, lbl) = tj_2027_tier(&l0.route, &l0.category);
            parts.push(format!("{lbl} {}", fmt_idr_dot(f)));
        } else {
            parts.push(format!("Single Moda {}", fmt_idr_dot(net_fare)));
        }
    }
    if has_non_jaklingko_rail {
        parts.push("KRL/LRT JB/KA Bandara terpisah".to_string());
    }
    if has_excluded_tj {
        parts.push("Royaltrans/Bandara non-integrasi".to_string());
    }

    Tariff2027Summary {
        net_fare_idr: net_fare,
        normal_fare_idr: normal_total,
        tap_out_total_idr: tap_out_total,
        cashback_idr: cashback_total,
        savings_idr: savings,
        total_km: total_km_i,
        scheme_label,
        breakdown_note: parts.join(" • "),
    }
}

pub fn estimate_rail_fare(mode: &str, num_stops: usize, dist_km: f64) -> i64 {
    match mode {
        "mrt" => (3000 + (num_stops.saturating_sub(1) as i64) * 1000).clamp(3000, 14000),
        "lrt_j" => 5000,
        "lrt_jb" => {
            let extra = (dist_km - 1.0).max(0.0);
            let raw = 5000 + ((extra * 700.0 / 100.0).round() as i64) * 100;
            raw.clamp(5000, 20000)
        }
        "krl" => {
            if dist_km <= 25.0 {
                3000
            } else {
                3000 + (((dist_km - 25.0) / 10.0).ceil() as i64) * 1000
            }
        }
        "ka_bandara" => 70000,
        _ => 3500,
    }
}

/// Returns current Jakarta (WIB = UTC+7) `(day_of_week 0=Mon..6=Sun, sec_of_day, "HH:MM")`.
pub fn current_wib_dow_and_sec() -> (u8, i32, String) {
    let unix_sec = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(1_766_394_000);
    let wib_sec = unix_sec + 7 * 3600;
    let day_num = wib_sec.div_euclid(86400);
    // 1970-01-01 was Thursday (index 3 when 0=Mon..6=Sun)
    let dow = (day_num + 3).rem_euclid(7) as u8;
    let sec_of_day = wib_sec.rem_euclid(86400) as i32;
    let hh = sec_of_day / 3600;
    let mm = (sec_of_day % 3600) / 60;
    (dow, sec_of_day, format!("{:02}:{:02}", hh, mm))
}

pub fn parse_time_str(time_str: Option<&str>) -> (i32, String) {
    if let Some(raw) = time_str {
        let s = raw.trim().replace('.', ":");
        let parts: Vec<&str> = s.split(':').collect();
        if parts.len() >= 2 {
            if let (Ok(h), Ok(m)) = (parts[0].parse::<i32>(), parts[1].parse::<i32>()) {
                if (0..=29).contains(&h) && (0..=59).contains(&m) {
                    return (h * 3600 + m * 60, format!("{:02}:{:02}", h % 24, m));
                }
            }
        } else if let Ok(h) = s.parse::<i32>() {
            if (0..=23).contains(&h) {
                return (h * 3600, format!("{:02}:00", h));
            }
        }
    }
    let (_, sec, hhmm) = current_wib_dow_and_sec();
    (sec, hhmm)
}

#[derive(Clone, Debug)]
pub struct Stop {
    pub stop_id: String,
    pub name: String,
    pub norm: String,
    pub lat: f64,
    pub lon: f64,
    pub is_brt: bool,
    pub mode: String,
    pub routes: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct Route {
    pub route_id: String,
    pub short_name: String,
    pub long_name: String,
    pub category: String,
    pub fare_idr: i64,
    pub color: String,
    pub mode: String,
}

#[derive(Clone, Debug)]
pub struct Trip {
    pub trip_id: String,
    pub route_id: String,
    pub service_id: String,
    pub headsign: String,
    pub direction_id: i32,
    pub shape_id: String,
}

#[derive(Clone, Debug)]
pub struct Poi {
    pub name: String,
    pub norm: String,
    pub aliases: Vec<String>,
    pub category: String,
    pub lat: f64,
    pub lon: f64,
    pub target_stop_name: Option<String>,
}

#[derive(Clone, Debug)]
pub struct SeedStop {
    pub stop_id: String,
    pub is_brt: bool,
    pub walk_m: i32,
    pub walk_sec: i32,
    pub cross_mode_pen: f64,
    pub is_motorized: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RouteLeg {
    pub route: String,
    pub route_name: String,
    pub category: String,
    pub mode: String,
    pub color: String,
    pub headsign: String,
    pub board_stop: String,
    pub alight_stop: String,
    pub board_stop_type: String,
    pub alight_stop_type: String,
    pub num_stops: usize,
    pub est_ride_min: i32,
    pub fare_idr: i64,
    pub coords: Vec<[f64; 2]>,
    pub board_coord: [f64; 2],
    pub alight_coord: [f64; 2],
    /// 1-indexed boarding position from the route's origin terminus (1 = terminus/empty bus, 2 = 2nd stop, ...).
    #[serde(default)]
    pub board_stop_seq: usize,
    /// Parallel active routes that directly serve the exact same board_stop -> alight_stop segment.
    #[serde(default)]
    pub alt_routes: Vec<String>,
    /// Approximate route distance along GTFS shape in km (used for official 2027 JakLingko multimodal fare).
    #[serde(default)]
    pub dist_km: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransferDetail {
    pub after_leg: usize,
    pub from_stop: String,
    pub to_stop: String,
    pub from_stop_type: String,
    pub to_stop_type: String,
    pub walk_m: i32,
    pub walk_min: i32,
    pub transfer_type: String,
    pub tap_note: String,
    pub from_coord: [f64; 2],
    pub to_coord: [f64; 2],
}

/// Street access routing profile for first-mile / last-mile legs (walk, ride avoiding tolls, drive allowing tolls).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccessProfile {
    /// Automatic: Walk for short access (<= 1.5 km), Ride (avoid tolls) for long access (> 1.5 km, e.g. AMARI).
    #[default]
    Auto,
    /// Walking streets only (footways, residential, non-toll roads; excludes motorways/tolls).
    Walk,
    /// Riding / Ojek / Motorcycle avoiding tolls (drivable non-motorway roads; excludes tolls & footways).
    RideNoToll,
    /// Driving / Car allowing tolls (includes motorways & toll roads).
    DriveToll,
}

impl AccessProfile {
    pub fn resolve_for_distance(self, straight_m: f64) -> Self {
        match self {
            Self::Auto => {
                if straight_m > 1500.0 {
                    Self::RideNoToll
                } else {
                    Self::Walk
                }
            }
            other => other,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Walk => "walk",
            Self::RideNoToll => "ride_no_toll",
            Self::DriveToll => "drive_toll",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Walk => "Walk",
            Self::RideNoToll => "Ride (No Toll)",
            Self::DriveToll => "Drive (Toll)",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s {
            "walk" => Self::Walk,
            "ride_no_toll" | "ride" => Self::RideNoToll,
            "drive_toll" | "drive" => Self::DriveToll,
            _ => Self::Auto,
        }
    }
}

/// Result of routing an access leg along real offline street geometry.
#[derive(Clone, Debug)]
pub struct StreetRouteResult {
    pub distance_m: i32,
    pub duration_sec: i32,
    pub polyline: Vec<[f64; 2]>, // [lon, lat]
    pub is_street_routed: bool,
}

/// Pluggable offline street router (implemented by `jak-map` using `jakarta.pmtiles`)
/// so `jak-router` can compute real street distances, durations, and polylines with zero circular crate deps.
pub trait StreetAccessRouter: Send + Sync {
    /// Compute a single street-following route from `from` ([lon, lat]) to `to` ([lon, lat]).
    fn route_access(&self, from: [f64; 2], to: [f64; 2], profile: AccessProfile) -> Option<StreetRouteResult>;

    /// Batch-route from `anchor` ([lon, lat]) to multiple candidate `targets` ([lon, lat]) in a single
    /// tile-decode + multi-target Dijkstra pass. Returns `(target_index, StreetRouteResult)` for reachable targets.
    fn route_many(
        &self,
        anchor: [f64; 2],
        targets: &[[f64; 2]],
        profile: AccessProfile,
    ) -> Vec<(usize, StreetRouteResult)>;
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WalkSegment {
    pub label: String,
    pub stop_name: String,
    pub stop_type: String,
    pub walk_m: i32,
    pub walk_min: i32,
    pub from_coord: [f64; 2],
    pub to_coord: [f64; 2],
    /// Effective street profile used: "walk", "ride_no_toll", or "drive_toll".
    #[serde(default)]
    pub access_mode: String,
    /// Street-following polyline `[lon, lat]` from `jakarta.pmtiles` (empty falls back to straight segment).
    #[serde(default)]
    pub polyline: Vec<[f64; 2]>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RouteOption {
    pub option: usize,
    pub transfers: usize,
    pub est_total_min: i32,
    pub est_fare_idr: i64,
    pub fare_note: Option<String>,
    /// Legacy 2026 estimated fare (kept alongside 2027 for instant zero-latency simulator toggling).
    #[serde(default)]
    pub fare_2026_idr: i64,
    /// Legacy 2026 fare note.
    #[serde(default)]
    pub fare_2026_note: Option<String>,
    /// New 2 January 2027 official JakLingko/TransJakarta net fare.
    #[serde(default)]
    pub fare_2027_idr: i64,
    /// Detailed 2 January 2027 tariff calculation breakdown.
    #[serde(default)]
    pub fare_2027: Option<Tariff2027Summary>,
    pub walk_start: Option<WalkSegment>,
    pub legs: Vec<RouteLeg>,
    pub transfers_detail: Vec<TransferDetail>,
    pub walk_end: Option<WalkSegment>,
}

impl RouteOption {
    /// Ensure both 2026 and 2027 fare fields are populated (supports restored pre-v0.3.9 routes seamlessly!)
    /// and switch `est_fare_idr` + `fare_note` to the requested tariff regime in 0 ms.
    pub fn apply_tariff_mode(&mut self, use_2027: bool) {
        if self.fare_2026_idr == 0 && !self.legs.is_empty() && self.fare_2027.is_none() {
            self.fare_2026_idr = self.est_fare_idr;
            self.fare_2026_note = self.fare_note.clone();
        }
        let s27 = self
            .fare_2027
            .clone()
            .unwrap_or_else(|| compute_tariff_2027(&self.legs));
        self.fare_2027_idr = s27.net_fare_idr;
        self.fare_2027 = Some(s27.clone());

        if use_2027 {
            self.est_fare_idr = s27.net_fare_idr;
            let diff = s27.net_fare_idr - self.fare_2026_idr;
            let cmp = if diff > 0 {
                format!("+{} vs 2026 ({})", fmt_idr_dot(diff), fmt_idr_dot(self.fare_2026_idr))
            } else if diff < 0 {
                format!("Hemat {} vs 2026 ({})", fmt_idr_dot(-diff), fmt_idr_dot(self.fare_2026_idr))
            } else {
                format!("Sama vs 2026 ({})", fmt_idr_dot(self.fare_2026_idr))
            };
            let prefix = if TariffMode::is_2027_cutover_reached() {
                "Tarif 2027"
            } else {
                "Sim 2 Jan 2027"
            };
            self.fare_note = Some(format!("{prefix} • {} • {cmp}", s27.breakdown_note));
        } else {
            self.est_fare_idr = self.fare_2026_idr;
            self.fare_note = self.fare_2026_note.clone();
        }
    }
}

impl RouteResponse {
    pub fn apply_tariff_mode(&mut self, use_2027: bool) {
        for opt in &mut self.options {
            opt.apply_tariff_mode(use_2027);
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RouteResponse {
    pub status: String,
    pub origin: String,
    pub destination: String,
    #[serde(default)]
    pub waypoints: Vec<String>,
    pub origin_coord: [f64; 2],
    pub destination_coord: [f64; 2],
    pub query_time: String,
    pub warning: Option<String>,
    pub candidates: Vec<String>,
    pub options: Vec<RouteOption>,
    pub elapsed_ms: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NearbyStop {
    pub stop_id: String,
    pub name: String,
    pub stop_type: String,
    pub mode: String,
    pub distance_m: i32,
    pub walk_min: i32,
    pub lat: f64,
    pub lon: f64,
    pub routes: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct RouteQueryOptions {
    pub time_str: Option<String>,
    pub brt_only: bool,
    pub max_transfers: usize,
    pub avoid_routes: Vec<String>,
    pub exclude_combos: Vec<Vec<String>>,
    pub avoid_modes: Vec<String>,
    pub preference: String,
    /// Prefer transferring/boarding closer to a long route's origin terminus for a better chance to get a seat.
    pub prefer_seat: bool,
    /// Street routing profile for first-mile / last-mile access legs (Auto, Walk, RideNoToll, DriveToll).
    pub access_profile: AccessProfile,
    /// Tariff regime (Auto = switches automatically on 2 Jan 2027 00:00 WIB; or force 2026 / Sim 2027).
    pub tariff_mode: TariffMode,
}

#[derive(Clone, Debug)]
enum Parent {
    Origin { sid: String, walk_m: i32, walk_sec: i32 },
    Walk { prev_sid: String, walk_m: i32, walk_sec: i32, is_off: bool, round: usize },
    Ride { board_sid: String, tid: String, b_idx: usize, a_idx: usize, ride_sec: i32, hw: i32, prev_round: usize },
}

pub struct TransitRouter {
    pub stops: HashMap<String, Stop>,
    pub stops_by_norm: HashMap<String, Vec<String>>,
    pub stop_list: Vec<Stop>,
    pub routes: HashMap<String, Route>,
    pub routes_by_short: HashMap<String, Vec<String>>,
    pub calendar: HashMap<String, i32>,
    pub trips: HashMap<String, Trip>,
    pub shapes: HashMap<String, Vec<[f64; 2]>>,
    pub trip_freqs: HashMap<String, Vec<(i32, i32, i32)>>,
    pub trip_stops: HashMap<String, Vec<(String, i32, i32)>>,
    pub stop_trips: HashMap<String, Vec<String>>,
    pub transfers: HashMap<String, Vec<(String, i32, i32, bool)>>,
    pub pois: Vec<Poi>,
    pub built_at: String,
    pub street_router: Option<Arc<dyn StreetAccessRouter>>,
    token_idf: HashMap<String, f64>,
    default_idf: f64,
    gazetteer_db: Option<Mutex<Connection>>,
    pub gazetteer_count: usize,
}

fn is_generic_place_token(tok: &str) -> bool {
    matches!(
        tok,
        "plaza"
            | "mall"
            | "mal"
            | "tower"
            | "gedung"
            | "menara"
            | "taman"
            | "pasar"
            | "jalan"
            | "jln"
            | "jl"
            | "simpang"
            | "jembatan"
            | "pintu"
            | "masuk"
            | "rusun"
            | "ruko"
            | "komplek"
            | "apartemen"
            | "hotel"
            | "rs"
            | "rumah"
            | "sakit"
            | "universitas"
            | "kampus"
            | "masjid"
            | "gereja"
            | "kantor"
            | "bank"
            | "kota"
            | "baru"
            | "indah"
            | "raya"
            | "selatan"
            | "utara"
            | "barat"
            | "timur"
            | "pusat"
            | "tengah"
            | "sbr"
            | "seberang"
            | "arah"
            | "st"
            | "halte"
            | "stasiun"
            | "terminal"
            | "shelter"
            | "jalur"
            | "jakarta"
            | "1"
            | "2"
            | "3"
            | "4"
            | "5"
            | "6"
            | "7"
            | "8"
            | "9"
    )
}

fn supplemental_jakarta_pois() -> Vec<Poi> {
    let raw: &[(&str, &[&str], &str, f64, f64, Option<&str>)] = &[
        (
            "Ratu Plaza",
            &["ratu plaza senayan", "ratu plaza sudirman", "mal ratu plaza", "mall ratu plaza"],
            "mall",
            -6.2273,
            106.8012,
            None,
        ),
        (
            "Pantai Pasir Putih PIK 2",
            &["pasir putih pik 2", "pasir putih", "pantai pasir putih", "white sand beach pik 2"],
            "landmark",
            -6.0805,
            106.7198,
            None,
        ),
        (
            "Aloha PIK 2",
            &["aloha", "aloha pasir putih", "aloha beach pik 2"],
            "landmark",
            -6.07072,
            106.71342,
            Some("Aloha"),
        ),
        (
            "Land's End PIK 2",
            &["lands end", "lands end pik 2", "land end pik 2"],
            "landmark",
            -6.07502,
            106.71597,
            Some("Pantai Pasir Putih 1"),
        ),
        (
            "Orange Groves PIK 2",
            &["orange groves", "orange grove pik 2", "orange groves pik2"],
            "landmark",
            -6.06794,
            106.70538,
            Some("Menara Syariah"),
        ),
        (
            "Indonesia Design District PIK 2",
            &["idd", "idd pik 2", "indonesia design district"],
            "mall",
            -6.06545,
            106.69240,
            Some("San Antonio"),
        ),
        (
            "Tokyo Riverside PIK 2",
            &["tokyo riverside", "tokyo riverside pik 2", "apartemen tokyo riverside"],
            "landmark",
            -6.04197,
            106.69333,
            Some("Tokyo Riverside Selatan"),
        ),
        (
            "Pantjoran PIK",
            &["pantjoran", "pantjoran pantai indah kapuk", "golf island pik"],
            "landmark",
            -6.09364,
            106.75068,
            Some("Pantai Maju"),
        ),
        (
            "By The Sea PIK",
            &["by the sea", "by the sea golf island"],
            "mall",
            -6.09364,
            106.75068,
            Some("Pantai Maju"),
        ),
        (
            "Cove at Batavia PIK",
            &["cove batavia", "cove at batavia", "batavia pik"],
            "landmark",
            -6.0908,
            106.7438,
            None,
        ),
        (
            "Senayan Park",
            &["spark", "senayan park mall", "spark senayan"],
            "mall",
            -6.2121,
            106.8037,
            None,
        ),
        (
            "Ashta District 8",
            &["ashta", "district 8", "ashta scbd", "ashta senopati"],
            "mall",
            -6.2286,
            106.8077,
            None,
        ),
        (
            "One Satrio",
            &["one satrio kuningan", "one satrio mega kuningan"],
            "mall",
            -6.2248,
            106.8249,
            None,
        ),
        (
            "Chillax Sudirman",
            &["chillax", "chillax jakarta"],
            "landmark",
            -6.2127,
            106.8213,
            None,
        ),
        (
            "M Bloc Space",
            &["m bloc", "mbloc", "m bloc blok m"],
            "landmark",
            -6.2423,
            106.7985,
            None,
        ),
        (
            "Pos Bloc Jakarta",
            &["pos bloc", "pos bloc pasar baru"],
            "landmark",
            -6.1669,
            106.8350,
            None,
        ),
        (
            "Hublife",
            &["hublife taman anggrek", "hublife jakarta"],
            "mall",
            -6.1780,
            106.7924,
            None,
        ),
        (
            "AEON Mall Jakarta Garden City",
            &["aeon jgc", "aeon cakung", "jakarta garden city"],
            "mall",
            -6.1726,
            106.9536,
            None,
        ),
        (
            "AEON Mall Tanjung Barat",
            &["aeon tanjung barat", "aeon tb"],
            "mall",
            -6.3064,
            106.8403,
            None,
        ),
        (
            "AEON Mall BSD",
            &["aeon bsd", "aeon bsd city"],
            "mall",
            -6.3046,
            106.6438,
            None,
        ),
        (
            "Summarecon Mall Serpong",
            &["sms", "sms serpong", "summarecon serpong"],
            "mall",
            -6.2408,
            106.6285,
            None,
        ),
        (
            "Summarecon Mall Bekasi",
            &["smb", "smb bekasi", "summarecon bekasi"],
            "mall",
            -6.2261,
            107.0010,
            None,
        ),
        (
            "Pakuwon Mall Bekasi",
            &["pakuwon bekasi", "pakuwon mall"],
            "mall",
            -6.2564,
            106.9904,
            None,
        ),
    ];
    raw.iter()
        .map(|&(name, aliases, cat, lat, lon, tsn)| Poi {
            name: name.to_string(),
            norm: normalize_text(name),
            aliases: aliases.iter().map(|a| normalize_text(a)).collect(),
            category: cat.to_string(),
            lat,
            lon,
            target_stop_name: tsn.map(|s| s.to_string()),
        })
        .collect()
}

impl TransitRouter {
    pub fn with_street_router(mut self, router: Arc<dyn StreetAccessRouter>) -> Self {
        self.street_router = Some(router);
        self
    }

    pub fn set_street_router(&mut self, router: Option<Arc<dyn StreetAccessRouter>>) {
        self.street_router = router;
    }

    pub fn open(db_path: &Path) -> Result<Self, String> {
        let conn = Connection::open(db_path).map_err(|e| format!("open db {}: {e}", db_path.display()))?;

        let mut stops = HashMap::new();
        let mut stops_by_norm: HashMap<String, Vec<String>> = HashMap::new();
        let mut stop_list = Vec::new();
        {
            let mut stmt = conn
                .prepare("SELECT stop_id, name, lat, lon, is_brt, mode, served_routes_json FROM stops")
                .map_err(|e| format!("stops query: {e}"))?;
            let rows = stmt
                .query_map([], |row| {
                    let rj: String = row.get(6)?;
                    let routes: Vec<String> = serde_json::from_str(&rj).unwrap_or_default();
                    let name: String = row.get(1)?;
                    let norm = normalize_text(&name);
                    Ok(Stop {
                        stop_id: row.get(0)?,
                        name,
                        norm,
                        lat: row.get(2)?,
                        lon: row.get(3)?,
                        is_brt: row.get::<_, i32>(4)? != 0,
                        mode: row.get(5)?,
                        routes,
                    })
                })
                .map_err(|e| format!("stops map: {e}"))?;
            for r in rows.flatten() {
                stops_by_norm.entry(r.norm.clone()).or_default().push(r.stop_id.clone());
                stops.insert(r.stop_id.clone(), r.clone());
                stop_list.push(r);
            }
        }

        let mut routes = HashMap::new();
        let mut routes_by_short: HashMap<String, Vec<String>> = HashMap::new();
        {
            let mut stmt = conn
                .prepare("SELECT route_id, short_name, long_name, route_desc, fare_idr, color, mode FROM routes")
                .map_err(|e| format!("routes query: {e}"))?;
            let rows = stmt
                .query_map([], |row| {
                    Ok(Route {
                        route_id: row.get(0)?,
                        short_name: row.get(1)?,
                        long_name: row.get(2)?,
                        category: row.get(3)?,
                        fare_idr: row.get(4)?,
                        color: row.get(5)?,
                        mode: row.get(6)?,
                    })
                })
                .map_err(|e| format!("routes map: {e}"))?;
            for r in rows.flatten() {
                routes_by_short
                    .entry(r.short_name.to_lowercase())
                    .or_default()
                    .push(r.route_id.clone());
                routes.insert(r.route_id.clone(), r);
            }
        }

        let mut calendar = HashMap::new();
        {
            let mut stmt = conn.prepare("SELECT service_id, days_mask FROM calendar").map_err(|e| format!("{e}"))?;
            let rows = stmt.query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, i32>(1)?))).map_err(|e| format!("{e}"))?;
            for (k, v) in rows.flatten() {
                calendar.insert(k, v);
            }
        }

        let mut trips = HashMap::new();
        {
            let mut stmt = conn
                .prepare("SELECT trip_id, route_id, service_id, headsign, direction_id, shape_id FROM trips")
                .map_err(|e| format!("{e}"))?;
            let rows = stmt
                .query_map([], |row| {
                    Ok(Trip {
                        trip_id: row.get(0)?,
                        route_id: row.get(1)?,
                        service_id: row.get(2)?,
                        headsign: row.get(3)?,
                        direction_id: row.get(4)?,
                        shape_id: row.get(5)?,
                    })
                })
                .map_err(|e| format!("{e}"))?;
            for t in rows.flatten() {
                trips.insert(t.trip_id.clone(), t);
            }
        }

        let mut shapes = HashMap::new();
        if let Ok(mut stmt) = conn.prepare("SELECT shape_id, coords_json FROM shapes") {
            if let Ok(rows) = stmt.query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))) {
                for (shid, cj) in rows.flatten() {
                    if let Ok(pts) = serde_json::from_str::<Vec<[f64; 2]>>(&cj) {
                        shapes.insert(shid, pts);
                    }
                }
            }
        }

        let mut trip_freqs: HashMap<String, Vec<(i32, i32, i32)>> = HashMap::new();
        {
            let mut stmt = conn
                .prepare("SELECT trip_id, start_sec, end_sec, headway_sec FROM trip_frequencies")
                .map_err(|e| format!("{e}"))?;
            let rows = stmt
                .query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, i32>(1)?, row.get::<_, i32>(2)?, row.get::<_, i32>(3)?)))
                .map_err(|e| format!("{e}"))?;
            for (tid, s, e, hw) in rows.flatten() {
                trip_freqs.entry(tid).or_default().push((s, e, hw));
            }
        }

        let mut trip_stops: HashMap<String, Vec<(String, i32, i32)>> = HashMap::new();
        let mut stop_trips: HashMap<String, Vec<String>> = HashMap::new();
        {
            let mut stmt = conn
                .prepare("SELECT trip_id, stop_id, arr_sec, dep_sec FROM trip_stops ORDER BY trip_id, seq")
                .map_err(|e| format!("{e}"))?;
            let rows = stmt
                .query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?, row.get::<_, i32>(2)?, row.get::<_, i32>(3)?)))
                .map_err(|e| format!("{e}"))?;
            for (tid, sid, arr, dep) in rows.flatten() {
                trip_stops.entry(tid.clone()).or_default().push((sid.clone(), arr, dep));
                let entry = stop_trips.entry(sid).or_default();
                if entry.last().map(|x| x.as_str()) != Some(tid.as_str()) {
                    entry.push(tid);
                }
            }
        }

        let mut transfers: HashMap<String, Vec<(String, i32, i32, bool)>> = HashMap::new();
        {
            let mut stmt = conn
                .prepare("SELECT from_stop_id, to_stop_id, walk_m, walk_sec, is_official FROM transfers")
                .map_err(|e| format!("{e}"))?;
            let rows = stmt
                .query_map([], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?, row.get::<_, i32>(2)?, row.get::<_, i32>(3)?, row.get::<_, i32>(4)? != 0))
                })
                .map_err(|e| format!("{e}"))?;
            for (a, b, wm, ws, off) in rows.flatten() {
                transfers.entry(a).or_default().push((b, wm, ws, off));
            }
        }

        let mut pois = Vec::new();
        {
            let mut stmt = conn
                .prepare("SELECT name, aliases_json, category, lat, lon, target_stop_name FROM pois")
                .map_err(|e| format!("{e}"))?;
            let rows = stmt
                .query_map([], |row| {
                    let name: String = row.get(0)?;
                    let aj: String = row.get(1)?;
                    let raw_a: Vec<String> = serde_json::from_str(&aj).unwrap_or_default();
                    let aliases = raw_a.into_iter().map(|a| normalize_text(&a)).collect();
                    Ok(Poi {
                        norm: normalize_text(&name),
                        name,
                        aliases,
                        category: row.get(2)?,
                        lat: row.get(3)?,
                        lon: row.get(4)?,
                        target_stop_name: row.get(5)?,
                    })
                })
                .map_err(|e| format!("{e}"))?;
            for p in rows.flatten() {
                pois.push(p);
            }
        }

        // Merge supplemental Jakarta POIs (e.g. Ratu Plaza, Pantai Pasir Putih PIK 2, Aloha PIK 2, SPARK, Ashta)
        // so users get accurate resolution immediately even on older bundled/OTA DB snapshots.
        {
            let existing: HashSet<String> = pois.iter().map(|p| p.norm.clone()).collect();
            for sp in supplemental_jakarta_pois() {
                if !existing.contains(&sp.norm) {
                    pois.push(sp);
                }
            }
        }

        // Precompute corpus IDF token weights across all stops & POIs (< 2 ms) so specific place names
        // ("pasir", "putih", "aloha", "ratu", "syariah") naturally outweigh generic words & area suffixes
        // ("plaza", "mall", "pik", "2", "jakarta", "selatan").
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut n_docs = 0usize;
        let mut add_doc = |text: &str| {
            n_docs += 1;
            let mut seen: HashSet<&str> = HashSet::new();
            for tok in text.split_whitespace() {
                if seen.insert(tok) {
                    *df.entry(tok.to_string()).or_insert(0) += 1;
                }
            }
        };
        for s in &stop_list {
            add_doc(&s.norm);
        }
        for p in &pois {
            add_doc(&p.norm);
            for a in &p.aliases {
                add_doc(a);
            }
        }
        let n_f = (n_docs as f64) + 1.0;
        let default_idf = n_f.ln() + 1.0;
        let token_idf: HashMap<String, f64> = df
            .into_iter()
            .map(|(k, c)| (k, (n_f / (c as f64 + 1.0)).ln() + 1.0))
            .collect();

        let built_at: String = conn
            .query_row("SELECT value FROM meta WHERE key = 'built_at'", [], |row| row.get(0))
            .unwrap_or_default();

        // Optional on-demand SQLite FTS5 Jabodetabek POI gazetteer (Overture Maps + OSM):
        // Zero extra RAM at startup (~1 MB capped SQLite page cache), < 1.5 ms FTS5 lookup!
        let has_gazetteer: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='gazetteer_pois'",
                [],
                |row| row.get(0),
            )
            .unwrap_or(0);
        let (gazetteer_db, gazetteer_count) = if has_gazetteer > 0 {
            let cnt: i64 = conn
                .query_row("SELECT COUNT(*) FROM gazetteer_pois", [], |row| row.get(0))
                .unwrap_or(0);
            let ro = Connection::open_with_flags(
                db_path,
                OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
            )
            .ok()
            .map(|c| {
                let _ = c.execute_batch("PRAGMA query_only = ON; PRAGMA cache_size = -1024; PRAGMA temp_store = MEMORY;");
                Mutex::new(c)
            });
            (ro, cnt.max(0) as usize)
        } else {
            (None, 0)
        };

        Ok(TransitRouter {
            stops,
            stops_by_norm,
            stop_list,
            routes,
            routes_by_short,
            calendar,
            trips,
            shapes,
            trip_freqs,
            trip_stops,
            stop_trips,
            transfers,
            pois,
            built_at,
            street_router: None,
            token_idf,
            default_idf,
            gazetteer_db,
            gazetteer_count,
        })
    }

    pub fn stats(&self) -> (usize, usize) {
        (self.stops.len(), self.routes.len())
    }

    pub fn nearest_stops_at(&self, lat: f64, lon: f64, limit: usize) -> Vec<NearbyStop> {
        let mut hits: Vec<(f64, &Stop)> = self
            .stop_list
            .iter()
            .filter(|s| (s.lat - lat).abs() <= 0.03 && (s.lon - lon).abs() <= 0.03)
            .map(|s| (haversine_m(lat, lon, s.lat, s.lon), s))
            .filter(|(d, _)| *d <= 2000.0)
            .collect();
        hits.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for (d, s) in hits {
            if !seen.insert(s.name.clone()) {
                continue;
            }
            let wm = d.round() as i32;
            out.push(NearbyStop {
                stop_id: s.stop_id.clone(),
                name: s.name.clone(),
                stop_type: stop_type_label(&s.mode, s.is_brt).to_string(),
                mode: s.mode.clone(),
                distance_m: wm,
                walk_min: if wm > 30 { ((wm as f64) / 72.0).round().max(1.0) as i32 } else { 0 },
                lat: s.lat,
                lon: s.lon,
                routes: s.routes.iter().take(8).cloned().collect(),
            });
            if out.len() >= limit {
                break;
            }
        }
        out
    }

    fn eff_token_weight(&self, tok: &str) -> f64 {
        let base = self.token_idf.get(tok).copied().unwrap_or(self.default_idf);
        if is_generic_place_token(tok) {
            base * 0.35
        } else {
            base
        }
    }

    fn score_match(&self, q: &str, q_stripped: &str, cand: &str) -> f64 {
        if q.is_empty() || cand.is_empty() {
            return 0.0;
        }
        if q == cand || q_stripped == cand {
            return 1.0;
        }
        let qu = if q_stripped.is_empty() { q } else { q_stripped };
        // Handle missing/extra spaces like "pik2" == "pik 2", "blokm" == "blok m"
        if qu.len() >= 4 && collapse_spaces(qu) == collapse_spaces(cand) {
            return 0.99;
        }
        if cand.split_whitespace().any(|w| w == qu)
            || cand.contains(&format!(" {qu} "))
            || cand.starts_with(&format!("{qu} "))
            || cand.ends_with(&format!(" {qu}"))
        {
            if is_generic_place_token(qu) {
                return 0.0;
            }
            return (0.74 + 0.17 * (qu.len() as f64 / cand.len().max(1) as f64)).min(0.91);
        }
        if qu.len() >= 4 && !is_generic_place_token(qu) && cand.contains(qu) {
            return 0.66 + 0.14 * (qu.len() as f64 / cand.len().max(1) as f64);
        }

        // IDF + head-position weighted token matching:
        // Prevents trailing district/area qualifiers ("pik 2", "senayan") or generic words ("plaza", "mall")
        // from hijacking specific venue/stop queries like "pasir putih pik 2" -> Pantai Pasir Putih,
        // "aloha pik 2" -> Aloha, or "ratu plaza" -> NEVER Plaza St. Manggarai!
        let q_toks: Vec<&str> = qu.split_whitespace().collect();
        let c_toks: Vec<&str> = cand.split_whitespace().collect();
        let c_set: HashSet<&str> = c_toks.iter().copied().collect();

        let mut matched_q_indices: Vec<usize> = Vec::new();
        let mut has_specific_match = false;
        for (qi, &qt) in q_toks.iter().enumerate() {
            if c_set.contains(qt) {
                matched_q_indices.push(qi);
                if !is_generic_place_token(qt) {
                    has_specific_match = true;
                }
            }
        }

        if !matched_q_indices.is_empty() && has_specific_match {
            let q_len_denom = q_toks.len().saturating_sub(1).max(1) as f64;
            let pos_w = |idx: usize| -> f64 { 1.18 - 0.18 * (idx as f64 / q_len_denom) };

            let mut q_total_w = 0.0f64;
            let mut matched_q_w = 0.0f64;
            let mut matched_c_w = 0.0f64;
            let mut seen_matched: HashSet<&str> = HashSet::new();
            for (qi, &qt) in q_toks.iter().enumerate() {
                let w = self.eff_token_weight(qt);
                let pw = w * pos_w(qi);
                q_total_w += pw;
                if c_set.contains(qt) {
                    matched_q_w += pw;
                    if seen_matched.insert(qt) {
                        matched_c_w += w;
                    }
                }
            }
            let mut c_total_w = 0.0f64;
            let mut seen_c: HashSet<&str> = HashSet::new();
            for &ct in &c_toks {
                if seen_c.insert(ct) {
                    c_total_w += self.eff_token_weight(ct);
                }
            }

            let q_cov = matched_q_w / q_total_w.max(1e-6);
            let w_jaccard = matched_c_w / (q_total_w.min(q_total_w) + c_total_w - matched_c_w).max(1e-6);

            // Bonus when 2+ matched tokens appear contiguously in order in both query & candidate
            // (e.g. "pasir putih" in "pasir putih pik 2" vs "pantai pasir putih")
            let mut contig_bonus = 0.0f64;
            if matched_q_indices.len() >= 2 {
                'outer: for i in 0..q_toks.len().saturating_sub(1) {
                    let a = q_toks[i];
                    let b = q_toks[i + 1];
                    if is_generic_place_token(a) && is_generic_place_token(b) {
                        continue;
                    }
                    for j in 0..c_toks.len().saturating_sub(1) {
                        if c_toks[j] == a && c_toks[j + 1] == b {
                            contig_bonus = 0.06;
                            break 'outer;
                        }
                    }
                }
            }

            // Head-specificity bonus/penalty: in "<venue> <area>" (3+ tokens), matching the leading
            // specific token ("pasir", "aloha", "menara"/"syariah", "san", "tokyo") strongly beats
            // matching only the trailing area qualifier ("pik 2").
            let first_specific_qi = q_toks.iter().position(|t| !is_generic_place_token(t));
            let head_adj = if let Some(hqi) = first_specific_qi {
                if c_set.contains(q_toks[hqi]) {
                    if q_toks.len() >= 3 { 0.07 } else { 0.03 }
                } else if q_toks.len() >= 3 {
                    -0.09
                } else {
                    -0.04
                }
            } else {
                0.0
            };

            let raw_sc = (0.48 + 0.44 * (0.62 * w_jaccard + 0.38 * q_cov) + contig_bonus + head_adj).min(0.94);
            if raw_sc >= 0.56 {
                return raw_sc;
            }
        }

        // Fast Damerau-Levenshtein fuzzy typo fallback (1-2 letter typos like "pamulanh" -> "pamulang", "mangarai" -> "manggarai")
        let qlen = qu.chars().count();
        if qlen >= 4 {
            let max_d = if qlen >= 7 { 2 } else { 1 };
            let clen = cand.chars().count();
            if qlen.abs_diff(clen) <= max_d {
                let d = damerau_levenshtein_bounded(qu, cand, max_d);
                if d <= max_d {
                    let sim = 1.0 - (d as f64 / qlen.max(clen).max(1) as f64);
                    if sim >= 0.72 {
                        return 0.56 + 0.30 * sim;
                    }
                }
            }
            // Single-word typo against multi-word candidate token (e.g. "gondangda" vs "stasiun gondangdia")
            if !qu.contains(' ') && !is_generic_place_token(qu) {
                let mut best_sim = 0.0f64;
                for w in cand.split_whitespace() {
                    if is_generic_place_token(w) {
                        continue;
                    }
                    let wlen = w.chars().count();
                    if wlen < 4 || qlen.abs_diff(wlen) > max_d {
                        continue;
                    }
                    let d = damerau_levenshtein_bounded(qu, w, max_d);
                    if d <= max_d {
                        let sim = 1.0 - (d as f64 / qlen.max(wlen).max(1) as f64);
                        if sim >= 0.75 && sim > best_sim {
                            best_sim = sim;
                        }
                    }
                }
                if best_sim >= 0.75 {
                    return 0.55 + 0.24 * best_sim;
                }
            }
        }
        0.0
    }

    fn seeds_around(&self, lat: f64, lon: f64) -> Vec<SeedStop> {
        let mut rail = Vec::new();
        let mut brt = Vec::new();
        let mut other = Vec::new();
        for s in &self.stop_list {
            if (s.lat - lat).abs() > 0.03 || (s.lon - lon).abs() > 0.03 {
                continue;
            }
            let d = haversine_m(lat, lon, s.lat, s.lon);
            if s.mode != "tj" && d <= 1500.0 {
                rail.push((d, s));
            } else if s.is_brt && d <= 1500.0 {
                brt.push((d, s));
            } else if !s.is_brt && d <= 800.0 {
                other.push((d, s));
            }
        }
        rail.sort_by(|a, b| a.0.total_cmp(&b.0));
        brt.sort_by(|a, b| a.0.total_cmp(&b.0));
        other.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut out = Vec::new();
        for (d, s) in rail.into_iter().take(5).chain(brt.into_iter().take(5)).chain(other.into_iter().take(6)) {
            let wm = d.round() as i32;
            out.push(SeedStop {
                stop_id: s.stop_id.clone(),
                is_brt: s.is_brt,
                walk_m: wm,
                walk_sec: if wm > 0 { ((wm as f64) / 1.2).round() as i32 } else { 0 },
                cross_mode_pen: 0.0,
                is_motorized: false,
            });
        }
        out
    }

    fn expand_stop_seeds(&self, stop: &Stop) -> Vec<SeedStop> {
        let mut out = vec![SeedStop {
            stop_id: stop.stop_id.clone(),
            is_brt: stop.is_brt,
            walk_m: 0,
            walk_sec: 0,
            cross_mode_pen: 0.0,
            is_motorized: false,
        }];
        let mut cands = Vec::new();
        for s in &self.stop_list {
            if s.stop_id == stop.stop_id {
                continue;
            }
            if (s.lat - stop.lat).abs() > 0.012 || (s.lon - stop.lon).abs() > 0.012 {
                continue;
            }
            let d = haversine_m(stop.lat, stop.lon, s.lat, s.lon);
            let max_d = if s.mode != "tj" || stop.mode != "tj" {
                750.0
            } else if s.is_brt {
                450.0
            } else {
                550.0
            };
            if d <= max_d {
                cands.push((d, s));
            }
        }
        cands.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (d, s) in cands.into_iter().take(16) {
            let wm = d.round() as i32;
            let pen = if stop.is_brt && !s.is_brt && s.mode == "tj" {
                240.0
            } else if s.is_brt != stop.is_brt || s.mode != stop.mode {
                60.0
            } else {
                0.0
            };
            out.push(SeedStop {
                stop_id: s.stop_id.clone(),
                is_brt: s.is_brt,
                walk_m: wm,
                walk_sec: ((wm as f64) / 1.2).round() as i32,
                cross_mode_pen: pen,
                is_motorized: false,
            });
        }
        out
    }

    fn seeds_around_wide(&self, lat: f64, lon: f64, radius_m: f64) -> HashMap<String, SeedStop> {
        let deg = (radius_m / 111_000.0) * 1.2 + 0.005;
        let mut hits: Vec<(f64, &Stop)> = self
            .stop_list
            .iter()
            .filter(|s| (s.lat - lat).abs() <= deg && (s.lon - lon).abs() <= deg)
            .map(|s| (haversine_m(lat, lon, s.lat, s.lon), s))
            .filter(|(d, _)| *d <= radius_m)
            .collect();
        hits.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut map = HashMap::new();
        for (d, s) in hits.into_iter().take(24) {
            let wm = d.round() as i32;
            map.insert(
                s.stop_id.clone(),
                SeedStop {
                    stop_id: s.stop_id.clone(),
                    is_brt: s.is_brt,
                    walk_m: wm,
                    walk_sec: if wm > 0 { ((wm as f64) / 1.2).round() as i32 } else { 0 },
                    cross_mode_pen: 0.0,
                    is_motorized: false,
                },
            );
        }
        map
    }

    /// Query the on-disk SQLite FTS5 Jabodetabek POI gazetteer (Overture Maps + OSM) in < 1.5 ms
    /// with zero RAM bloat. Returns `(score, display_name, lat, lon)`.
    fn query_gazetteer(&self, q: &str, q_stripped: &str) -> Option<(f64, String, f64, f64)> {
        let lock = self.gazetteer_db.as_ref()?;
        let qu = if q_stripped.is_empty() { q } else { q_stripped };
        if qu.len() < 3 {
            return None;
        }
        let conn = lock.lock().ok()?;

        // 1. Ultra-fast exact norm index lookup (< 0.05 ms)
        if let Ok(mut stmt) = conn.prepare_cached(
            "SELECT name, norm, lat, lon, priority FROM gazetteer_pois WHERE norm = ?1 OR norm = ?2 ORDER BY priority DESC LIMIT 6",
        ) {
            if let Ok(mut rows) = stmt.query([q, qu]) {
                if let Ok(Some(row)) = rows.next() {
                    let name: String = row.get(0).ok()?;
                    let lat: f64 = row.get(2).ok()?;
                    let lon: f64 = row.get(3).ok()?;
                    let prio: i32 = row.get(4).unwrap_or(50);
                    let sc = 0.97 + (prio.clamp(0, 100) as f64 / 100.0) * 0.025;
                    return Some((sc, name, lat, lon));
                }
            }
        }

        // 2. FTS5 token search (< 1.2 ms): require specific non-generic tokens so generic words never flood results
        let clean_toks: Vec<String> = qu
            .split_whitespace()
            .map(|t| t.chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>())
            .filter(|t| t.len() >= 2)
            .collect();
        if clean_toks.is_empty() {
            return None;
        }
        let spec_toks: Vec<&String> = clean_toks
            .iter()
            .filter(|t| !is_generic_place_token(t.as_str()))
            .collect();
        if spec_toks.is_empty() {
            return None;
        }

        let mut cands: Vec<(String, String, f64, f64, i32)> = Vec::new();
        let run_fts = |match_expr: &str, limit: i64, out: &mut Vec<(String, String, f64, f64, i32)>| {
            if let Ok(mut stmt) = conn.prepare_cached(
                "SELECT p.name, p.norm, p.lat, p.lon, p.priority \
                 FROM gazetteer_fts f \
                 JOIN gazetteer_pois p ON p.id = f.rowid \
                 WHERE gazetteer_fts MATCH ?1 \
                 ORDER BY p.priority DESC \
                 LIMIT ?2",
            ) {
                if let Ok(rows) = stmt.query_map(rusqlite::params![match_expr, limit], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, f64>(2)?,
                        row.get::<_, f64>(3)?,
                        row.get::<_, i32>(4)?,
                    ))
                }) {
                    for r in rows.flatten() {
                        out.push(r);
                    }
                }
            }
        };

        // Pass A: AND of all tokens (exact multi-word phrase/subset match, e.g. "living" AND "world" AND "alam" AND "sutera")
        if clean_toks.len() <= 5 {
            let and_all = clean_toks
                .iter()
                .map(|t| format!("\"{t}\""))
                .collect::<Vec<_>>()
                .join(" AND ");
            run_fts(&and_all, 24, &mut cands);
        }
        // Pass B: AND of specific tokens (handles extra words like "mall living world" or "rs pondok indah")
        if cands.len() < 4 && spec_toks.len() != clean_toks.len() {
            let and_spec = spec_toks
                .iter()
                .take(4)
                .map(|t| format!("\"{t}\""))
                .collect::<Vec<_>>()
                .join(" AND ");
            run_fts(&and_spec, 30, &mut cands);
        }
        // Pass C: Prefix match on specific token(s) (handles typos like "treasy tower" -> "trea*" -> "Treasury Tower")
        if cands.is_empty() {
            if spec_toks.len() == 1 && spec_toks[0].len() >= 4 {
                run_fts(&format!("{}*", spec_toks[0]), 24, &mut cands);
                if cands.is_empty() && spec_toks[0].len() >= 5 {
                    let pfx = &spec_toks[0][..4];
                    if clean_toks.len() >= 2 {
                        let others: Vec<String> = clean_toks
                            .iter()
                            .filter(|t| t.as_str() != spec_toks[0].as_str())
                            .take(2)
                            .map(|t| format!("\"{t}\""))
                            .collect();
                        if !others.is_empty() {
                            run_fts(&format!("{pfx}* AND {}", others.join(" AND ")), 32, &mut cands);
                        }
                    }
                    if cands.is_empty() {
                        run_fts(&format!("{pfx}*"), 32, &mut cands);
                    }
                }
            } else if spec_toks.len() >= 2 {
                let or_spec = spec_toks
                    .iter()
                    .take(3)
                    .map(|t| format!("\"{t}\""))
                    .collect::<Vec<_>>()
                    .join(" OR ");
                run_fts(&or_spec, 32, &mut cands);
            }
        }

        let mut best: Option<(f64, String, f64, f64)> = None;
        for (name, norm, lat, lon, prio) in cands {
            let base_sc = self.score_match(q, q_stripped, &norm);
            if base_sc < 0.62 {
                continue;
            }
            let prio_adj = ((prio.clamp(0, 100) as f64 - 55.0) / 100.0) * 0.04;
            let final_sc = (base_sc + prio_adj - 0.015).min(0.985);
            if final_sc >= 0.60 && best.as_ref().map(|b| final_sc > b.0).unwrap_or(true) {
                best = Some((final_sc, name, lat, lon));
            }
        }
        best
    }

    fn resolve_place(&self, query: &str) -> Result<(String, [f64; 2], Option<String>, Vec<SeedStop>), Vec<String>> {
        // Live GPS coordinate token: "@gps:<lat>,<lon>|<optional_label>"
        // Routes directly from the user's actual GPS coordinates instead of snapping to the nearest stop first,
        // so walking distances reflect where the user actually stands (e.g. Shelter PIK 2 vs Mega Kuningan PIK 2).
        if let Some(rest) = query.trim().strip_prefix("@gps:") {
            let (coords_part, label_part) = match rest.split_once('|') {
                Some((c, l)) => (c.trim(), l.trim()),
                None => (rest.trim(), ""),
            };
            if let Some((lat_s, lon_s)) = coords_part.split_once(',') {
                if let (Ok(lat), Ok(lon)) = (lat_s.trim().parse::<f64>(), lon_s.trim().parse::<f64>()) {
                    let mut seeds = self.seeds_around(lat, lon);
                    if seeds.is_empty() {
                        seeds = self.seeds_around_wide(lat, lon, 7500.0).into_values().collect();
                    }
                    if seeds.is_empty() {
                        return Err(vec![]);
                    }
                    let display = if label_part.is_empty() {
                        "My Location".to_string()
                    } else {
                        format!("My Location ({label_part})")
                    };
                    return Ok((display, [lon, lat], None, seeds));
                }
            }
        }

        let (q, mode_pref) = extract_mode_pref(query);
        let q_stripped = strip_generic_prefix(&q);
        if q.is_empty() {
            return Err(vec![]);
        }

        let mut best_poi: Option<(f64, &Poi)> = None;
        for p in &self.pois {
            let mut sc = self.score_match(&q, &q_stripped, &p.norm);
            for a in &p.aliases {
                sc = sc.max(self.score_match(&q, &q_stripped, a));
            }
            if sc >= 0.999 {
                sc = if p.category == "halte_alias" {
                    1.03
                } else if p.category == "gazetteer" {
                    0.985
                } else {
                    1.02
                };
            } else if p.category == "gazetteer" {
                sc -= 0.04;
            }
            if sc >= 0.55 && best_poi.map(|(b, _)| sc > b).unwrap_or(true) {
                best_poi = Some((sc, p));
            }
        }

        let mut best_stop: Option<(f64, &Stop)> = None;
        if mode_pref.is_some() || best_poi.map(|(sc, _)| sc < 1.02).unwrap_or(true) {
            for s in &self.stop_list {
                let mut sc = self.score_match(&q, &q_stripped, &s.norm);
                if sc < 0.55 {
                    continue;
                }
                if mode_pref == Some("non_brt") {
                    sc += if s.is_brt { -0.25 } else { 0.08 };
                } else if mode_pref == Some("brt") {
                    sc += if s.is_brt { 0.12 } else { -0.20 };
                } else if sc >= 0.999 {
                    sc = if s.is_brt || s.mode != "tj" { 1.01 } else { 0.995 };
                } else if s.is_brt || s.mode != "tj" {
                    sc += 0.04;
                }
                if best_stop.map(|(b, _)| sc > b).unwrap_or(true) {
                    best_stop = Some((sc, s));
                }
            }
        }

        // Query the 95K+ Jabodetabek Overture + OSM FTS5 gazetteer on demand (< 1.5 ms)
        // whenever curated POIs / transit stops did not yield an exact (>= 0.99) match.
        let top_curated_or_stop = best_poi
            .map(|(s, _)| s)
            .unwrap_or(0.0)
            .max(best_stop.map(|(s, _)| s).unwrap_or(0.0));
        let best_gaz = if mode_pref.is_none() && top_curated_or_stop < 0.99 {
            self.query_gazetteer(&q, &q_stripped)
        } else {
            None
        };

        if let Some((gs, gname, glat, glon)) = best_gaz {
            if gs > top_curated_or_stop {
                let mut seeds = self.seeds_around(glat, glon);
                if seeds.is_empty() {
                    seeds = self.seeds_around_wide(glat, glon, 7500.0).into_values().collect();
                }
                if !seeds.is_empty() {
                    return Ok((gname, [glon, glat], None, seeds));
                }
            }
        }

        let use_poi = match (best_poi, best_stop) {
            (Some((ps, _)), Some((ss, _))) => ps >= ss,
            (Some(_), None) => true,
            _ => false,
        };

        if use_poi {
            let p = best_poi.unwrap().1;
            if let Some(target_nm) = &p.target_stop_name {
                let tn = normalize_text(target_nm);
                if let Some(sids) = self.stops_by_norm.get(&tn) {
                    if let Some(s) = sids.first().and_then(|id| self.stops.get(id)) {
                        return Ok((p.name.clone(), [s.lon, s.lat], Some(s.stop_id.clone()), self.expand_stop_seeds(s)));
                    }
                }
            }
            let mut seeds = self.seeds_around(p.lat, p.lon);
            if seeds.is_empty() {
                seeds = self.seeds_around_wide(p.lat, p.lon, 7500.0).into_values().collect();
            }
            if seeds.is_empty() {
                return Err(vec![]);
            }
            return Ok((p.name.clone(), [p.lon, p.lat], None, seeds));
        }

        if let Some((_, s)) = best_stop {
            return Ok((s.name.clone(), [s.lon, s.lat], Some(s.stop_id.clone()), self.expand_stop_seeds(s)));
        }
        Err(vec![])
    }

    pub fn slice_trip_shape(&self, trip_id: &str, b_idx: usize, a_idx: usize) -> Vec<[f64; 2]> {
        let Some(t_stops) = self.trip_stops.get(trip_id) else { return vec![] };
        if a_idx <= b_idx || a_idx >= t_stops.len() {
            return vec![];
        }
        let stop_coords: Vec<[f64; 2]> = t_stops[b_idx..=a_idx]
            .iter()
            .filter_map(|(sid, _, _)| self.stops.get(sid).map(|s| [s.lon, s.lat]))
            .collect();
        let Some(trip) = self.trips.get(trip_id) else { return stop_coords };
        let Some(shape) = self.shapes.get(&trip.shape_id) else { return stop_coords };
        if shape.len() < 2 {
            return stop_coords;
        }
        let n_sh = shape.len();
        let window = ((n_sh as f64 * 0.45) as usize).max(80);
        let mut cursor = 0usize;
        let mut start_sh = 0usize;
        let mut end_sh = 0usize;
        for (k, (sid, _, _)) in t_stops.iter().enumerate().take(a_idx + 1) {
            let Some(st) = self.stops.get(sid) else { continue };
            let hi = (cursor + window).min(n_sh);
            let mut best_j = cursor;
            let mut best_d2 = 1e9_f64;
            for j in cursor..hi {
                let dx = shape[j][0] - st.lon;
                let dy = shape[j][1] - st.lat;
                let d2 = dx * dx + dy * dy;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_j = j;
                }
            }
            if best_d2 < 0.0002 {
                cursor = best_j;
            }
            if k == b_idx {
                start_sh = cursor;
            }
            if k == a_idx {
                end_sh = cursor;
            }
        }
        if end_sh > start_sh && !stop_coords.is_empty() {
            let mut out = Vec::with_capacity(end_sh - start_sh + 3);
            out.push(stop_coords[0]);
            out.extend_from_slice(&shape[start_sh..=end_sh]);
            out.push(*stop_coords.last().unwrap());
            return out;
        }
        stop_coords
    }

    fn run_raptor_pass(
        &self,
        orig_seeds: &HashMap<String, SeedStop>,
        dest_seeds: &HashMap<String, SeedStop>,
        active_trips: &HashMap<String, i32>,
        max_transfers: usize,
        prefer_brt_backbone: bool,
        soft_avoid: &HashSet<String>,
        seat_pen_per_stop_sec: f64,
        orig_coord: [f64; 2],
        dest_coord: [f64; 2],
        orig_matched: Option<&str>,
        dest_matched: Option<&str>,
    ) -> Vec<(f64, RouteOption)> {
        let inf = 1e12_f64;
        let max_legs = max_transfers + 1;
        let mut round_cost: Vec<HashMap<String, f64>> = vec![HashMap::new(); max_legs + 1];
        let mut round_parent: Vec<HashMap<String, Parent>> = vec![HashMap::new(); max_legs + 1];

        // Pedestrian walk reluctance (2.4x) for walking legs, vs true travel time (1.15x) for motorized
        // ride/drive access legs (e.g. AMARI night fallback) so Pluit (Corridor 9) beats slower stops cleanly.
        let walk_rank_cost = |walk_m: i32, walk_sec: i32, is_motorized: bool| -> f64 {
            if is_motorized {
                (walk_sec as f64) * 1.15
            } else {
                (walk_sec as f64) * 2.4 + ((walk_m - 600).max(0) as f64) * 2.0
            }
        };

        for (sid, seed) in orig_seeds {
            let walk_cost = walk_rank_cost(seed.walk_m, seed.walk_sec, seed.is_motorized);
            round_cost[0].insert(sid.clone(), walk_cost + seed.cross_mode_pen);
            round_parent[0].insert(
                sid.clone(),
                Parent::Origin { sid: sid.clone(), walk_m: seed.walk_m, walk_sec: seed.walk_sec },
            );
        }

        let mut marked: HashSet<String> = orig_seeds.keys().cloned().collect();
        let mut dest_cands: Vec<(f64, usize, String)> = Vec::new();

        for r in 1..=max_legs {
            let prev_cost = round_cost[r - 1].clone();
            let mut cur_cost: HashMap<String, f64> = HashMap::new();
            let mut cur_parent: HashMap<String, Parent> = HashMap::new();

            let mut trips_to_scan: HashSet<&String> = HashSet::new();
            for sid in &marked {
                if let Some(tids) = self.stop_trips.get(sid) {
                    for tid in tids {
                        if active_trips.contains_key(tid) {
                            trips_to_scan.insert(tid);
                        }
                    }
                }
            }

            let mut improved: HashSet<String> = HashSet::new();
            for tid in trips_to_scan {
                let trip = &self.trips[tid];
                let route = &self.routes[&trip.route_id];
                if prefer_brt_backbone && route.mode != "tj" {
                    continue;
                }
                let hw = active_trips[tid];
                let wait_pen = ((hw as f64) * 0.5).min(MAX_WAIT_PEN_SEC);
                let mut cat_pen = category_penalty_sec(&route.category);
                let t_stops = &self.trip_stops[tid];
                if prefer_brt_backbone && route.category != "BRT" {
                    let touches_brt = t_stops.iter().any(|(s, _, _)| self.stops.get(s).map(|st| st.is_brt).unwrap_or(false));
                    let hits_dest = t_stops.iter().any(|(s, _, _)| dest_seeds.contains_key(s));
                    if !(touches_brt || hits_dest) {
                        cat_pen += 900.0;
                    } else if route.category == "Mikrotrans" {
                        cat_pen += 600.0;
                    }
                }
                let t_pen = if r > 1 {
                    if seat_pen_per_stop_sec > 0.0 { TRANSFER_PENALTY_SEC * 0.45 } else { TRANSFER_PENALTY_SEC }
                } else {
                    0.0
                };
                let av_pen = if soft_avoid.contains(&route.short_name.to_lowercase()) { 1800.0 } else { 0.0 };
                let board_overhead = wait_pen + cat_pen + t_pen + av_pen;
                let can_seat_bias = seat_pen_per_stop_sec > 0.0
                    && r >= 2
                    && t_stops.len() >= 10
                    && route.category != "Mikrotrans";

                let mut best_board_eff = inf;
                let mut best_board_idx: Option<usize> = None;
                let mut best_board_dep = 0;
                let mut best_board_sid = String::new();

                // Secondary seat-first board tracker: prefers boarding near the route's terminus (low idx)
                // and is ONLY applied on long rides (ride_sec >= 1500s / 25 min), so short feeder hops
                // like `1 (Senayan -> ASEAN/Blok M)` are never penalized!
                let mut seat_board_eff = inf;
                let mut seat_board_idx: Option<usize> = None;
                let mut seat_board_dep = 0;
                let mut seat_board_sid = String::new();

                for (idx, (sid, arr_sec, dep_sec)) in t_stops.iter().enumerate() {
                    if let Some(b_idx) = best_board_idx {
                        if sid != &best_board_sid {
                            let ride_sec = (*arr_sec - best_board_dep).max(0);
                            let mut arr_cost = best_board_eff + *arr_sec as f64;
                            let mut chosen_b_idx = b_idx;
                            let mut chosen_b_sid = &best_board_sid;
                            let mut chosen_ride_sec = ride_sec;

                            if can_seat_bias && ride_sec >= 1500 {
                                // Apply seat penalty to standard boarder on long rides
                                arr_cost += (b_idx as f64).min(12.0) * seat_pen_per_stop_sec;
                                if let Some(sb_idx) = seat_board_idx {
                                    if sid != &seat_board_sid {
                                        let s_ride = (*arr_sec - seat_board_dep).max(0);
                                        let s_cost = seat_board_eff + *arr_sec as f64;
                                        if s_cost < arr_cost {
                                            arr_cost = s_cost;
                                            chosen_b_idx = sb_idx;
                                            chosen_b_sid = &seat_board_sid;
                                            chosen_ride_sec = s_ride;
                                        }
                                    }
                                }
                            }

                            if arr_cost < *cur_cost.get(sid).unwrap_or(&inf)
                                && arr_cost < *round_cost[r - 1].get(sid).unwrap_or(&inf)
                            {
                                cur_cost.insert(sid.clone(), arr_cost);
                                cur_parent.insert(
                                    sid.clone(),
                                    Parent::Ride {
                                        board_sid: chosen_b_sid.clone(),
                                        tid: tid.clone(),
                                        b_idx: chosen_b_idx,
                                        a_idx: idx,
                                        ride_sec: chosen_ride_sec,
                                        hw,
                                        prev_round: r - 1,
                                    },
                                );
                                improved.insert(sid.clone());
                            }
                        }
                    }

                    if best_board_idx.is_some()
                        && self.stops.get(sid).map(|s| TAPOUT_TERMINAL_NAMES.contains(&s.norm.as_str())).unwrap_or(false)
                    {
                        best_board_eff = inf;
                        best_board_idx = None;
                        seat_board_eff = inf;
                        seat_board_idx = None;
                    }

                    if let Some(&pc) = prev_cost.get(sid) {
                        let mut reboard_pen = 0.0;
                        if r > 1 {
                            if let Some(Parent::Ride { .. }) = round_parent[r - 1].get(sid) {
                                let st = &self.stops[sid];
                                let same_rail = (st.mode == "krl" || st.mode == "lrt_jb") && route.mode == st.mode;
                                let must_tapout = !same_rail
                                    && (!st.is_brt || TAPOUT_TERMINAL_NAMES.contains(&st.norm.as_str()) || route.category == "Mikrotrans");
                                if must_tapout {
                                    reboard_pen = if prefer_brt_backbone { 1800.0 } else { 480.0 };
                                }
                            }
                        }
                        let cand_eff = pc + board_overhead + reboard_pen - *dep_sec as f64;
                        if cand_eff < best_board_eff {
                            best_board_eff = cand_eff;
                            best_board_idx = Some(idx);
                            best_board_dep = *dep_sec;
                            best_board_sid = sid.clone();
                        }
                        if can_seat_bias {
                            let seat_cand_eff = cand_eff + (idx as f64).min(12.0) * seat_pen_per_stop_sec;
                            if seat_cand_eff < seat_board_eff {
                                seat_board_eff = seat_cand_eff;
                                seat_board_idx = Some(idx);
                                seat_board_dep = *dep_sec;
                                seat_board_sid = sid.clone();
                            }
                        }
                    }
                }
            }

            for sid in &improved {
                if let Some(ds) = dest_seeds.get(sid) {
                    let walk_c = walk_rank_cost(ds.walk_m, ds.walk_sec, ds.is_motorized);
                    dest_cands.push((cur_cost[sid] + walk_c + ds.cross_mode_pen, r, sid.clone()));
                }
            }

            round_cost[r] = cur_cost.clone();
            round_parent[r] = cur_parent;

            let mut next_marked = improved.clone();
            if r < max_legs {
                for sid in &improved {
                    let base_c = cur_cost[sid];
                    if let Some(trs) = self.transfers.get(sid) {
                        for (to_sid, wm, ws, is_off) in trs {
                            if to_sid == sid {
                                continue;
                            }
                            let mut wc = base_c + *ws as f64;
                            if !*is_off {
                                wc += if prefer_brt_backbone { 1800.0 } else { 480.0 };
                            }
                            if wc < *round_cost[r].get(to_sid).unwrap_or(&inf)
                                && wc < *prev_cost.get(to_sid).unwrap_or(&inf)
                            {
                                round_cost[r].insert(to_sid.clone(), wc);
                                round_parent[r].insert(
                                    to_sid.clone(),
                                    Parent::Walk { prev_sid: sid.clone(), walk_m: *wm, walk_sec: *ws, is_off: *is_off, round: r },
                                );
                                next_marked.insert(to_sid.clone());
                                if let Some(ds) = dest_seeds.get(to_sid) {
                                    let walk_c = walk_rank_cost(ds.walk_m, ds.walk_sec, ds.is_motorized);
                                    dest_cands.push((wc + walk_c + ds.cross_mode_pen, r, to_sid.clone()));
                                }
                            }
                        }
                    }
                }
            }
            marked = next_marked;
            if marked.is_empty() {
                break;
            }
        }

        dest_cands.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut out = Vec::new();
        for (cost, r_end, dest_sid) in dest_cands.into_iter().take(60) {
            if let Some(opt) = self.reconstruct(
                r_end,
                &dest_sid,
                &round_parent,
                &dest_seeds[&dest_sid],
                orig_coord,
                dest_coord,
                orig_matched,
                dest_matched,
            ) {
                // Allow opposite-direction terminus re-boarding of the same route ONLY as a 2-leg
                // origin-to-terminus turnaround at the exact same stop (e.g. T31 arah PIK 2 ->
                // Shelter PIK 2 -> T31 arah Blok M). Reject ALL mid-journey same-route reversals
                // and cross-road U-turns (e.g. 1A -> JAK.52 -> Jln. Elang Laut -> Sbr. -> JAK.52).
                let unique_routes: HashSet<&str> = opt
                    .legs
                    .iter()
                    .map(|l| l.route.as_str())
                    .collect();
                let is_valid_terminus_turnaround = opt.legs.len() == 2
                    && opt.legs[0].route == opt.legs[1].route
                    && opt.legs[0].headsign != opt.legs[1].headsign
                    && haversine_m(
                        opt.legs[0].alight_coord[1],
                        opt.legs[0].alight_coord[0],
                        opt.legs[1].board_coord[1],
                        opt.legs[1].board_coord[0],
                    ) <= 15.0;
                let routes_ok = unique_routes.len() == opt.legs.len() || is_valid_terminus_turnaround;
                // Reject backtracking loops AND useless destination-overshoot legs
                // (e.g. already arriving at Term. Poris Plawad then boarding T12 away to Taman Royal!)
                let dest_norm = dest_matched
                    .and_then(|sid| self.stops.get(sid))
                    .map(|s| normalize_text(&s.name));
                let mut visited_stops: HashSet<String> = HashSet::new();
                let mut visited_coords: Vec<[f64; 2]> = Vec::new();
                let mut has_loop = false;
                for (li, leg) in opt.legs.iter().enumerate() {
                    let b = normalize_text(&leg.board_stop);
                    let a = normalize_text(&leg.alight_stop);
                    if b == a || visited_stops.contains(&a) {
                        has_loop = true;
                        break;
                    }
                    if !is_valid_terminus_turnaround
                        && visited_coords.iter().any(|c| {
                            haversine_m(c[1], c[0], leg.alight_coord[1], leg.alight_coord[0]) <= 120.0
                        })
                    {
                        has_loop = true;
                        break;
                    }
                    if let Some(dn) = &dest_norm {
                        if &b == dn || (li + 1 < opt.legs.len() && &a == dn) {
                            has_loop = true;
                            break;
                        }
                    }
                    visited_stops.insert(b);
                    visited_stops.insert(a);
                    visited_coords.push(leg.board_coord);
                    visited_coords.push(leg.alight_coord);
                }
                // Reject useless origin-detour loops (e.g. riding 8K -> 8 back to Tanjung Duren Arah Timur
                // when Tanjung Duren Arah Timur is already an immediate origin stop!).
                if !has_loop && opt.legs.len() >= 2 {
                    let orig_stop_norms: HashSet<String> = orig_seeds
                        .iter()
                        .filter(|(_, s)| s.walk_m <= 650)
                        .filter_map(|(sid, _)| self.stops.get(sid).map(|st| normalize_text(&st.name)))
                        .collect();
                    for leg in opt.legs.iter().skip(1) {
                        if orig_stop_norms.contains(&normalize_text(&leg.board_stop)) {
                            has_loop = true;
                            break;
                        }
                    }
                }
                if !has_loop && opt.legs.len() >= 2 {
                    if let Some(last) = opt.legs.last() {
                        if let (Some(bc), Some(ac)) = (last.coords.first(), last.coords.last()) {
                            let d_board = haversine_m(bc[1], bc[0], dest_coord[1], dest_coord[0]);
                            let d_alight = haversine_m(ac[1], ac[0], dest_coord[1], dest_coord[0]);
                            if d_board <= 600.0 && d_alight > d_board + 80.0 {
                                has_loop = true;
                            }
                        }
                    }
                }
                if !has_loop && routes_ok && !opt.legs.is_empty() {
                    out.push((cost, opt));
                }
            }
        }
        out
    }

    fn reconstruct(
        &self,
        r_end: usize,
        dest_sid: &str,
        round_parent: &[HashMap<String, Parent>],
        dest_seed: &SeedStop,
        orig_coord: [f64; 2],
        dest_coord: [f64; 2],
        orig_matched: Option<&str>,
        dest_matched: Option<&str>,
    ) -> Option<RouteOption> {
        enum Step {
            Walk { from_sid: String, to_sid: String, walk_m: i32, walk_sec: i32, is_sky: bool },
            Ride { board_sid: String, alight_sid: String, tid: String, b_idx: usize, a_idx: usize, ride_sec: i32, hw: i32 },
        }
        let mut steps = Vec::new();
        let mut cur_r = r_end;
        let mut cur_sid = dest_sid.to_string();
        let (start_sid, start_wm, start_ws);

        let mut guard = 0;
        loop {
            guard += 1;
            if guard > 20 {
                return None;
            }
            match round_parent[cur_r].get(&cur_sid)? {
                Parent::Origin { sid, walk_m, walk_sec } => {
                    start_sid = sid.clone();
                    start_wm = *walk_m;
                    start_ws = *walk_sec;
                    break;
                }
                Parent::Walk { prev_sid, walk_m, walk_sec, is_off, round } => {
                    steps.push(Step::Walk {
                        from_sid: prev_sid.clone(),
                        to_sid: cur_sid.clone(),
                        walk_m: *walk_m,
                        walk_sec: *walk_sec,
                        is_sky: *is_off,
                    });
                    cur_sid = prev_sid.clone();
                    cur_r = *round;
                }
                Parent::Ride { board_sid, tid, b_idx, a_idx, ride_sec, hw, prev_round } => {
                    steps.push(Step::Ride {
                        board_sid: board_sid.clone(),
                        alight_sid: cur_sid.clone(),
                        tid: tid.clone(),
                        b_idx: *b_idx,
                        a_idx: *a_idx,
                        ride_sec: *ride_sec,
                        hw: *hw,
                    });
                    cur_sid = board_sid.clone();
                    cur_r = *prev_round;
                }
            }
        }
        steps.reverse();

        let mut extra_wm = 0;
        let mut extra_ws = 0;
        while let Some(Step::Walk { walk_m, walk_sec, .. }) = steps.last() {
            extra_wm += *walk_m;
            extra_ws += *walk_sec;
            steps.pop();
        }
        if steps.is_empty() {
            return None;
        }

        let mut legs: Vec<RouteLeg> = Vec::new();
        let mut leg_sids: Vec<(String, String)> = Vec::new();
        let mut leg_dists: Vec<f64> = Vec::new();
        let mut transfers_detail: Vec<TransferDetail> = Vec::new();
        let mut pending_walk: Option<(String, String, i32, i32, bool)> = None;
        let mut total_sec = start_ws + dest_seed.walk_sec + extra_ws;

        for st in steps {
            match st {
                Step::Walk { from_sid, to_sid, walk_m, walk_sec, is_sky } => {
                    if !legs.is_empty() {
                        pending_walk = Some((from_sid, to_sid, walk_m, walk_sec, is_sky));
                    }
                }
                Step::Ride { board_sid, alight_sid, tid, b_idx, a_idx, ride_sec, hw } => {
                    let trip = &self.trips[&tid];
                    let route = &self.routes[&trip.route_id];
                    let bs = &self.stops[&board_sid];
                    let as_ = &self.stops[&alight_sid];
                    if let Some(prev_leg) = legs.last() {
                        let prev_alight_sid = &leg_sids.last().unwrap().1;
                        let is_mikro = prev_leg.category == "Mikrotrans" || route.category == "Mikrotrans";
                        if let Some((f_sid, t_sid, wm, ws, is_sky)) = pending_walk.take() {
                            let fs = &self.stops[&f_sid];
                            let ts = &self.stops[&t_sid];
                            let (ttype, note) = if is_sky && prev_leg.mode == "tj" && route.mode == "tj" && !is_mikro {
                                ("skybridge_brt", "no tap-out")
                            } else if is_sky {
                                ("intermodal_skybridge", "tap out & tap in")
                            } else {
                                ("street_walk", "tap out & tap in")
                            };
                            transfers_detail.push(TransferDetail {
                                after_leg: legs.len(),
                                from_stop: fs.name.clone(),
                                to_stop: ts.name.clone(),
                                from_stop_type: stop_type_label(&fs.mode, fs.is_brt).to_string(),
                                to_stop_type: stop_type_label(&ts.mode, ts.is_brt).to_string(),
                                walk_m: wm,
                                walk_min: ((ws as f64) / 60.0).round().max(1.0) as i32,
                                transfer_type: ttype.to_string(),
                                tap_note: note.to_string(),
                                from_coord: [fs.lon, fs.lat],
                                to_coord: [ts.lon, ts.lat],
                            });
                            total_sec += ws;
                        } else {
                            let is_tapout = TAPOUT_TERMINAL_NAMES.contains(&bs.norm.as_str());
                            let (ttype, note) = if prev_leg.mode == route.mode
                                && (route.mode == "krl" || route.mode == "lrt_jb")
                                && prev_alight_sid == &board_sid
                            {
                                ("in_station_rail", "change platform inside station, no tap-out")
                            } else if prev_leg.mode == "tj"
                                && route.mode == "tj"
                                && bs.is_brt
                                && !is_tapout
                                && !is_mikro
                                && prev_alight_sid == &board_sid
                            {
                                ("in_station_brt", "stay inside halte, no tap-out")
                            } else if is_tapout {
                                ("same_stop_street", "tap out & tap in again")
                            } else {
                                ("same_stop_street", "re-board at same stop, tap card")
                            };
                            transfers_detail.push(TransferDetail {
                                after_leg: legs.len(),
                                from_stop: prev_leg.alight_stop.clone(),
                                to_stop: bs.name.clone(),
                                from_stop_type: prev_leg.alight_stop_type.clone(),
                                to_stop_type: stop_type_label(&bs.mode, bs.is_brt).to_string(),
                                walk_m: 0,
                                walk_min: 0,
                                transfer_type: ttype.to_string(),
                                tap_note: note.to_string(),
                                from_coord: [bs.lon, bs.lat],
                                to_coord: [bs.lon, bs.lat],
                            });
                        }
                    }

                    let coords = self.slice_trip_shape(&tid, b_idx, a_idx);
                    let dist_km = polyline_km(&coords, [bs.lon, bs.lat], [as_.lon, as_.lat]);
                    legs.push(RouteLeg {
                        route: route.short_name.clone(),
                        route_name: route.long_name.clone(),
                        category: route.category.clone(),
                        mode: route.mode.clone(),
                        color: route.color.clone(),
                        headsign: trip.headsign.clone(),
                        board_stop: bs.name.clone(),
                        alight_stop: as_.name.clone(),
                        board_stop_type: stop_type_label(&bs.mode, bs.is_brt).to_string(),
                        alight_stop_type: stop_type_label(&as_.mode, as_.is_brt).to_string(),
                        num_stops: a_idx.saturating_sub(b_idx).max(1),
                        est_ride_min: ((ride_sec as f64) / 60.0).round().max(1.0) as i32,
                        fare_idr: route.fare_idr,
                        coords,
                        board_coord: [bs.lon, bs.lat],
                        alight_coord: [as_.lon, as_.lat],
                        board_stop_seq: b_idx + 1,
                        alt_routes: Vec::new(),
                        dist_km,
                    });
                    leg_sids.push((board_sid, alight_sid));
                    leg_dists.push(dist_km);
                    total_sec += ride_sec + (hw / 2).min(600);
                }
            }
        }
        if legs.is_empty() {
            return None;
        }

        // Group same-gate legs for exact per-mode & multi-tap fare calculation
        let mut groups: Vec<Vec<usize>> = vec![vec![0]];
        for i in 1..legs.len() {
            let tt = transfers_detail[i - 1].transfer_type.as_str();
            if matches!(tt, "in_station_brt" | "skybridge_brt" | "in_station_rail") {
                groups.last_mut().unwrap().push(i);
            } else {
                groups.push(vec![i]);
            }
        }
        let mut group_fares: Vec<(&str, i64)> = Vec::new();
        for grp in &groups {
            let gmode = legs[grp[0]].mode.as_str();
            let f = if gmode == "tj" {
                grp.iter().map(|&idx| legs[idx].fare_idr).max().unwrap_or(3500)
            } else {
                let stops: usize = grp.iter().map(|&idx| legs[idx].num_stops).sum();
                let km: f64 = grp.iter().map(|&idx| leg_dists[idx]).sum();
                estimate_rail_fare(gmode, stops, km)
            };
            group_fares.push((gmode, f));
        }
        let est_fare: i64 = group_fares.iter().map(|(_, f)| *f).sum();
        let modes_used: HashSet<&str> = legs.iter().map(|l| l.mode.as_str()).collect();
        let mut notes = Vec::new();
        let paid_taps = group_fares.iter().filter(|(_, f)| *f > 0).count();
        if modes_used.len() == 1 && modes_used.contains("tj") && est_fare >= 7000 {
            notes.push(format!("Regular e-money ~Rp {} ({} taps); Rp 3.500-5.000 via JakLingko (within 3h).", est_fare, paid_taps));
        } else if ["tj", "mrt", "lrt_j"].iter().filter(|m| modes_used.contains(**m)).count() >= 2 {
            let jl: i64 = group_fares.iter().filter(|(m, _)| matches!(*m, "tj" | "mrt" | "lrt_j")).map(|(_, f)| *f).sum();
            if jl > 10000 {
                notes.push(format!("TJ+MRT/LRT Jakarta capped at Rp 10,000 via JakLingko (within 3h)."));
            }
        }
        if modes_used.contains("ka_bandara") {
            notes.push("KA Bandara uses separate Rp 70,000 airport rail ticket.".to_string());
        }
        if legs.iter().any(|l| l.category == "Mikrotrans") {
            notes.push("Mikrotrans (JAK) Rp 0 (tap card required).".to_string());
        }

        let start_st = &self.stops[&start_sid];
        let walk_start = if start_wm > 30 || (orig_matched.is_some() && orig_matched != Some(start_sid.as_str()) && start_wm > 0) {
            Some(WalkSegment {
                label: "Walk to stop".to_string(),
                stop_name: start_st.name.clone(),
                stop_type: stop_type_label(&start_st.mode, start_st.is_brt).to_string(),
                walk_m: start_wm,
                walk_min: ((start_ws as f64) / 60.0).round().max(1.0) as i32,
                from_coord: orig_coord,
                to_coord: [start_st.lon, start_st.lat],
                access_mode: String::new(),
                polyline: Vec::new(),
            })
        } else {
            None
        };

        let final_sid = &leg_sids.last().unwrap().1;
        let final_st = &self.stops[final_sid];
        let final_wm = dest_seed.walk_m + extra_wm;
        let final_ws = dest_seed.walk_sec + extra_ws;
        let walk_end = if final_wm > 30 || (dest_matched.is_some() && dest_matched != Some(final_sid.as_str()) && final_wm > 0) {
            Some(WalkSegment {
                label: "Walk to destination".to_string(),
                stop_name: final_st.name.clone(),
                stop_type: stop_type_label(&final_st.mode, final_st.is_brt).to_string(),
                walk_m: final_wm,
                walk_min: ((final_ws as f64) / 60.0).round().max(1.0) as i32,
                from_coord: [final_st.lon, final_st.lat],
                to_coord: dest_coord,
                access_mode: String::new(),
                polyline: Vec::new(),
            })
        } else {
            None
        };

        let fare_2026_note = if notes.is_empty() { None } else { Some(notes.join(" ")) };
        let summary_2027 = compute_tariff_2027(&legs);
        let fare_2027_idr = summary_2027.net_fare_idr;

        Some(RouteOption {
            option: 1,
            transfers: legs.len().saturating_sub(1),
            est_total_min: ((total_sec as f64) / 60.0).round().max(1.0) as i32,
            est_fare_idr: est_fare,
            fare_note: fare_2026_note.clone(),
            fare_2026_idr: est_fare,
            fare_2026_note,
            fare_2027_idr,
            fare_2027: Some(summary_2027),
            walk_start,
            legs,
            transfers_detail,
            walk_end,
        })
    }

    pub fn find_route(&self, origin: &str, destination: &str, opts: &RouteQueryOptions) -> RouteResponse {
        let t0 = Instant::now();
        let (query_sec, query_hhmm) = parse_time_str(opts.time_str.as_deref());
        let (orig_name, orig_coord, orig_matched, orig_seed_list) = match self.resolve_place(origin) {
            Ok(v) => v,
            Err(cands) => {
                return RouteResponse {
                    status: "not_found".to_string(),
                    origin: origin.to_string(),
                    destination: destination.to_string(),
                    waypoints: vec![],
                    origin_coord: [106.827, -6.195],
                    destination_coord: [106.827, -6.195],
                    query_time: query_hhmm,
                    warning: Some(format!("Origin '{}' not found.", origin)),
                    candidates: cands,
                    options: vec![],
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                }
            }
        };
        let (dest_name, dest_coord, dest_matched, dest_seed_list) = match self.resolve_place(destination) {
            Ok(v) => v,
            Err(cands) => {
                return RouteResponse {
                    status: "not_found".to_string(),
                    origin: orig_name,
                    destination: destination.to_string(),
                    waypoints: vec![],
                    origin_coord: orig_coord,
                    destination_coord: orig_coord,
                    query_time: query_hhmm,
                    warning: Some(format!("Destination '{}' not found.", destination)),
                    candidates: cands,
                    options: vec![],
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                }
            }
        };

        let orig_seeds: HashMap<String, SeedStop> = orig_seed_list.into_iter().map(|s| (s.stop_id.clone(), s)).collect();
        let dest_seeds: HashMap<String, SeedStop> = dest_seed_list.into_iter().map(|s| (s.stop_id.clone(), s)).collect();

        let mut avoid_m: HashSet<String> = HashSet::new();
        for m in &opts.avoid_modes {
            match m.to_lowercase().as_str() {
                "rail" => {
                    for x in ["mrt", "lrt_j", "lrt_jb", "krl", "ka_bandara"] {
                        avoid_m.insert(x.to_string());
                    }
                }
                "lrt" => {
                    avoid_m.insert("lrt_j".to_string());
                    avoid_m.insert("lrt_jb".to_string());
                }
                other => {
                    avoid_m.insert(other.to_string());
                }
            }
        }

        let (dow, _, _) = current_wib_dow_and_sec();
        let day_bit = 1i32 << dow;
        // Routes that have normal daily (SH) service shouldn't show Sunday Car Free Day (HM)
        // diversions after 10:00 WIB on Sundays either.
        let routes_with_sh: HashSet<&String> = self
            .trips
            .values()
            .filter(|t| t.service_id == "SH")
            .map(|t| &t.route_id)
            .collect();

        let mut active_trips: HashMap<String, i32> = HashMap::new();
        for (tid, trip) in &self.trips {
            if !self.trip_stops.contains_key(tid) {
                continue;
            }
            let mask = *self.calendar.get(&trip.service_id).unwrap_or(&0);
            if (mask & day_bit) == 0 {
                continue;
            }
            if trip.service_id == "HM" && query_sec >= 10 * 3600 && routes_with_sh.contains(&trip.route_id) {
                continue;
            }
            let route = &self.routes[&trip.route_id];
            if opts.brt_only && route.category != "BRT" {
                continue;
            }
            if avoid_m.contains(&route.mode) || (avoid_m.contains("mikrotrans") && route.category == "Mikrotrans") {
                continue;
            }
            if let Some(freqs) = self.trip_freqs.get(tid) {
                if let Some(hw) = freqs.iter().filter(|(s, e, _)| *s <= query_sec && query_sec < *e).map(|(_, _, hw)| *hw).min() {
                    active_trips.insert(tid.clone(), hw);
                }
            }
        }

        let max_tr = if opts.max_transfers > 0 { opts.max_transfers } else { 3 };
        let soft_av: HashSet<String> = opts.avoid_routes.iter().map(|s| s.to_lowercase()).collect();

        let mut all_cands = self.run_raptor_pass(
            &orig_seeds,
            &dest_seeds,
            &active_trips,
            max_tr,
            false,
            &soft_av,
            0.0,
            orig_coord,
            dest_coord,
            orig_matched.as_deref(),
            dest_matched.as_deref(),
        );
        if !opts.brt_only {
            all_cands.extend(self.run_raptor_pass(
                &orig_seeds,
                &dest_seeds,
                &active_trips,
                max_tr,
                true,
                &soft_av,
                0.0,
                orig_coord,
                dest_coord,
                orig_matched.as_deref(),
                dest_matched.as_deref(),
            ));
        }

        // Seat-first / early-boarding passes: favor transferring closer to a long route's terminus
        // (e.g. boarding T31 at Blok M [stop #1] or ASEAN/CSW [stop #2] instead of crowded Petamburan [stop #6])!
        if opts.prefer_seat {
            let seat_tr = max_tr.max(3);
            for seat_pen in [950.0_f64, 1750.0_f64] {
                all_cands.extend(self.run_raptor_pass(
                    &orig_seeds,
                    &dest_seeds,
                    &active_trips,
                    seat_tr,
                    false,
                    &soft_av,
                    seat_pen,
                    orig_coord,
                    dest_coord,
                    orig_matched.as_deref(),
                    dest_matched.as_deref(),
                ));
                if !opts.brt_only {
                    all_cands.extend(self.run_raptor_pass(
                        &orig_seeds,
                        &dest_seeds,
                        &active_trips,
                        seat_tr,
                        true,
                        &soft_av,
                        seat_pen,
                        orig_coord,
                        dest_coord,
                        orig_matched.as_deref(),
                        dest_matched.as_deref(),
                    ));
                }
            }
        }

        // Feeder-diversification passes: when a shared corridor has multiple parallel feeder buses
        // (e.g. Tanjung Duren -> Petamburan/Senayan served by 9A, 3F, 9E, 9) leading into a single
        // bottleneck trunk like T31, soft-avoiding the winning feeder surfaces 3F and 9E as Options 2 & 3!
        if !all_cands.is_empty() {
            let mut div_av = soft_av.clone();
            let seat_p = if opts.prefer_seat { 420.0 } else { 0.0 };
            for _ in 0..2 {
                // Find the shortest/feeder leg of the current fastest candidate that isn't already avoided
                let feeder_to_avoid = all_cands
                    .iter()
                    .filter(|(_, o)| o.legs.len() >= 2)
                    .min_by_key(|(_, o)| o.est_total_min)
                    .and_then(|(_, o)| {
                        // Prefer avoiding a feeder leg (not the longest bottleneck trunk leg!)
                        let max_leg_min = o.legs.iter().map(|l| l.est_ride_min).max().unwrap_or(0);
                        o.legs
                            .iter()
                            .find(|l| {
                                let k = l.route.to_lowercase();
                                !div_av.contains(&k) && l.est_ride_min < max_leg_min
                            })
                            .or_else(|| o.legs.first().filter(|l| !div_av.contains(&l.route.to_lowercase())))
                            .map(|l| l.route.to_lowercase())
                    });
                let Some(f_route) = feeder_to_avoid else { break };
                div_av.insert(f_route);
                all_cands.extend(self.run_raptor_pass(
                    &orig_seeds,
                    &dest_seeds,
                    &active_trips,
                    max_tr,
                    false,
                    &div_av,
                    seat_p,
                    orig_coord,
                    dest_coord,
                    orig_matched.as_deref(),
                    dest_matched.as_deref(),
                ));
            }
        }

        // 2027 Intra-City Budget Pass:
        // Under the 2 Jan 2027 tariff, Transjabodetabek lines (T31, T11, S61, B11, D11, etc.) cost
        // Rp 10,000 flat even for stops inside Jakarta, whereas intra-city BRT/Non-BRT lines (e.g. 1A
        // at Pantai Maju / Food Street / The Violin) cost only Rp 5,000 (half price!).
        // Because time-minimizing RAPTOR lets a faster Rp 10,000 Transjabodetabek trunk overwrite slower
        // Rp 5,000 intra-city arrival labels, run one fast budget pass excluding Rp 10k+ TJ routes with
        // a widened non-BRT walk radius (1.6 km, or 2.2 km in Cheaper mode) so users near a boundary
        // (e.g. between Simpang Empat and Pantai Maju) always see the Rp 5,000 intra-city option!
        let use_2027_tariff = opts.tariff_mode.is_2027_effective();
        if use_2027_tariff && !all_cands.is_empty() {
            let has_expensive_tj = all_cands.iter().any(|(_, o)| {
                o.legs.iter().any(|l| l.mode == "tj" && tj_2027_tier(&l.route, &l.category).0 >= 10_000)
            });
            if has_expensive_tj {
                let budget_trips: HashMap<String, i32> = active_trips
                    .iter()
                    .filter(|(tid, _)| {
                        self.trips
                            .get(*tid)
                            .and_then(|t| self.routes.get(&t.route_id))
                            .map(|r| !(r.mode == "tj" && tj_2027_tier(&r.short_name, &r.category).0 >= 10_000))
                            .unwrap_or(true)
                    })
                    .map(|(k, &v)| (k.clone(), v))
                    .collect();
                if !budget_trips.is_empty() {
                    let budget_radius = if opts.preference == "cheapest" { 2200.0 } else { 1600.0 };
                    let mut budget_orig = orig_seeds.clone();
                    for (sid, seed) in self.seeds_around_wide(orig_coord[1], orig_coord[0], budget_radius) {
                        budget_orig.entry(sid).or_insert(seed);
                    }
                    let mut budget_dest = dest_seeds.clone();
                    for (sid, seed) in self.seeds_around_wide(dest_coord[1], dest_coord[0], budget_radius) {
                        budget_dest.entry(sid).or_insert(seed);
                    }
                    all_cands.extend(self.run_raptor_pass(
                        &budget_orig,
                        &budget_dest,
                        &budget_trips,
                        max_tr,
                        false,
                        &soft_av,
                        0.0,
                        orig_coord,
                        dest_coord,
                        orig_matched.as_deref(),
                        dest_matched.as_deref(),
                    ));
                }
            }
        }

        // Outer-suburb / regional hub fallback: expand radius progressively (1.8 km -> 6.5 km)
        for radius_m in [1800.0, 6500.0] {
            if !all_cands.is_empty() {
                break;
            }
            let wide_orig = self.seeds_around_wide(orig_coord[1], orig_coord[0], radius_m);
            let wide_dest = self.seeds_around_wide(dest_coord[1], dest_coord[0], radius_m);
            if !wide_orig.is_empty() && !wide_dest.is_empty() {
                all_cands.extend(self.run_raptor_pass(
                    &wide_orig,
                    &wide_dest,
                    &active_trips,
                    max_tr,
                    false,
                    &soft_av,
                    0.0,
                    orig_coord,
                    dest_coord,
                    orig_matched.as_deref(),
                    dest_matched.as_deref(),
                ));
            }
        }

        // Late-night / after-hours AMARI closest-stop fallback:
        // When daytime routes (e.g. T31 / 1A ending at 22:00) are inactive, route via the closest
        // stops served by active 24h AMARI night buses (Corridors 1–14) / active night transit,
        // ranked by REAL offline street-routed travel time & distance (not straight-line across airports/rivers!).
        let coord_key = |c: [f64; 2]| -> (i64, i64) {
            ((c[0] * 100_000.0).round() as i64, (c[1] * 100_000.0).round() as i64)
        };
        let mut amari_used_orig = false;
        let mut amari_used_dest = false;
        let mut amari_single_stop_note: Option<String> = None;
        let mut orig_street_cache: HashMap<(i64, i64), (AccessProfile, StreetRouteResult)> = HashMap::new();
        let mut dest_street_cache: HashMap<(i64, i64), (AccessProfile, StreetRouteResult)> = HashMap::new();

        if all_cands.is_empty() && !active_trips.is_empty() {
            let mut active_stop_ids: HashSet<&str> = HashSet::new();
            let mut amari_brt_stop_ids: HashSet<&str> = HashSet::new();
            for tid in active_trips.keys() {
                let is_brt_trip = self
                    .trips
                    .get(tid)
                    .and_then(|t| self.routes.get(&t.route_id))
                    .is_some_and(|r| r.category == "BRT");
                if let Some(stops_seq) = self.trip_stops.get(tid) {
                    for ts in stops_seq {
                        active_stop_ids.insert(ts.0.as_str());
                        if is_brt_trip {
                            amari_brt_stop_ids.insert(ts.0.as_str());
                        }
                    }
                }
            }

            let nearest_active_seeds = |lat: f64,
                                        lon: f64,
                                        prefer_brt_only: bool,
                                        reverse_poly: bool,
                                        cache: &mut HashMap<(i64, i64), (AccessProfile, StreetRouteResult)>|
             -> HashMap<String, SeedStop> {
                let pool = if prefer_brt_only && !amari_brt_stop_ids.is_empty() {
                    &amari_brt_stop_ids
                } else {
                    &active_stop_ids
                };
                let mut dists: Vec<(f64, &Stop)> = self
                    .stops
                    .values()
                    .filter(|s| pool.contains(s.stop_id.as_str()))
                    .map(|s| (haversine_m(lat, lon, s.lat, s.lon), s))
                    .filter(|(d, _)| *d <= 30_000.0)
                    .collect();
                dists.sort_by(|a, b| a.0.total_cmp(&b.0));
                // Keep top 24 straight-line candidates so stops like Pluit (#7 straight-line from PIK 2,
                // but shortest & fastest by real road!) are always evaluated alongside Corridor 3 stops.
                let cand_stops: Vec<(f64, &Stop)> = dists.into_iter().take(24).collect();
                let mut out = HashMap::new();

                if let (Some(sr), Some(&(min_d, _))) = (&self.street_router, cand_stops.first()) {
                    let eff_profile = opts.access_profile.resolve_for_distance(min_d);
                    let targets: Vec<[f64; 2]> = cand_stops.iter().map(|(_, s)| [s.lon, s.lat]).collect();
                    let mut routed = sr.route_many([lon, lat], &targets, eff_profile);
                    if !routed.is_empty() {
                        routed.sort_by(|a, b| {
                            a.1.duration_sec
                                .cmp(&b.1.duration_sec)
                                .then_with(|| a.1.distance_m.cmp(&b.1.distance_m))
                        });
                        let min_dur = routed[0].1.duration_sec;
                        let min_dist = routed[0].1.distance_m;
                        let (max_extra_dist, max_extra_dur) = match eff_profile {
                            AccessProfile::DriveToll => (3500, 420),
                            _ => (1800, 360),
                        };
                        // Keep the closest reachable AMARI stop per active corridor within the local
                        // access radius so the router compares genuinely closest AMARI hubs (e.g. Pluit
                        // Corridors 9/12 vs Rawa Buaya Corridor 3) without sending the user 4+ km deeper
                        // into the city past closer AMARI hubs!
                        let mut seen_routes: HashSet<String> = HashSet::new();
                        for (idx, mut res) in routed {
                            let s = cand_stops[idx].1;
                            let within_window = res.distance_m <= min_dist + max_extra_dist
                                && res.duration_sec <= min_dur + max_extra_dur;
                            if !within_window && out.len() >= 2 {
                                continue;
                            }
                            let stop_routes: Vec<String> = self
                                .stop_trips
                                .get(&s.stop_id)
                                .map(|tids| {
                                    tids.iter()
                                        .filter(|tid| active_trips.contains_key(*tid))
                                        .filter_map(|tid| self.trips.get(tid))
                                        .filter_map(|t| self.routes.get(&t.route_id))
                                        .map(|r| r.short_name.clone())
                                        .collect::<HashSet<_>>()
                                        .into_iter()
                                        .collect()
                                })
                                .unwrap_or_default();
                            let adds_new_corridor =
                                stop_routes.iter().any(|r| !seen_routes.contains(r));
                            if !adds_new_corridor && out.len() >= 3 {
                                continue;
                            }
                            for r in stop_routes {
                                seen_routes.insert(r);
                            }
                            if reverse_poly {
                                res.polyline.reverse();
                            }
                            out.insert(
                                s.stop_id.clone(),
                                SeedStop {
                                    stop_id: s.stop_id.clone(),
                                    walk_m: res.distance_m,
                                    walk_sec: res.duration_sec.max(30),
                                    is_brt: s.is_brt,
                                    cross_mode_pen: 0.0,
                                    // Long AMARI access legs are ranked by real street duration (1.15x),
                                    // never distorted by short-walk (+2.0 s/m) pedestrian reluctance.
                                    is_motorized: eff_profile != AccessProfile::Walk || res.distance_m > 2500,
                                },
                            );
                            cache.insert(coord_key([s.lon, s.lat]), (eff_profile, res));
                            if out.len() >= 10 {
                                break;
                            }
                        }
                        if !out.is_empty() {
                            return out;
                        }
                    }
                }

                // Fallback if no street router or outside PMTiles coverage
                for (d, s) in cand_stops.into_iter().take(16) {
                    let eff_p = opts.access_profile.resolve_for_distance(d);
                    let wm = (d * 1.25).round() as i32;
                    let ws = match eff_p {
                        AccessProfile::DriveToll => ((wm as f64) / 11.5).round().max(60.0) as i32,
                        AccessProfile::RideNoToll => ((wm as f64) / 7.5).round().max(60.0) as i32,
                        AccessProfile::Walk | AccessProfile::Auto => ((wm as f64) / 1.25).round().max(1.0) as i32,
                    };
                    out.insert(
                        s.stop_id.clone(),
                        SeedStop {
                            stop_id: s.stop_id.clone(),
                            walk_m: wm,
                            walk_sec: ws,
                            is_brt: s.is_brt,
                            cross_mode_pen: 0.0,
                            is_motorized: eff_p != AccessProfile::Walk,
                        },
                    );
                }
                out
            };

            let orig_has_active = orig_seeds.keys().any(|sid| active_stop_ids.contains(sid.as_str()));
            let dest_has_active = dest_seeds.keys().any(|sid| active_stop_ids.contains(sid.as_str()));

            let amari_orig = if orig_has_active {
                orig_seeds.clone()
            } else {
                amari_used_orig = true;
                nearest_active_seeds(orig_coord[1], orig_coord[0], true, false, &mut orig_street_cache)
            };
            let amari_dest = if dest_has_active {
                dest_seeds.clone()
            } else {
                amari_used_dest = true;
                nearest_active_seeds(dest_coord[1], dest_coord[0], true, true, &mut dest_street_cache)
            };

            if !amari_orig.is_empty() && !amari_dest.is_empty() {
                all_cands.extend(self.run_raptor_pass(
                    &amari_orig,
                    &amari_dest,
                    &active_trips,
                    max_tr.max(3),
                    false,
                    &soft_av,
                    0.0,
                    orig_coord,
                    dest_coord,
                    orig_matched.as_deref(),
                    dest_matched.as_deref(),
                ));
                if !opts.brt_only {
                    all_cands.extend(self.run_raptor_pass(
                        &amari_orig,
                        &amari_dest,
                        &active_trips,
                        max_tr.max(3),
                        true,
                        &soft_av,
                        0.0,
                        orig_coord,
                        dest_coord,
                        orig_matched.as_deref(),
                        dest_matched.as_deref(),
                    ));
                }
            }
            // If still empty (e.g. both ends had an active non-AMARI stop or mapped to the same AMARI stop),
            // retry with both ends expanded to nearest active stops, and otherwise report the closest AMARI stop.
            if all_cands.is_empty() {
                let both_o = nearest_active_seeds(orig_coord[1], orig_coord[0], false, false, &mut orig_street_cache);
                let both_d = nearest_active_seeds(dest_coord[1], dest_coord[0], false, true, &mut dest_street_cache);
                if !both_o.is_empty() && !both_d.is_empty() {
                    amari_used_orig = !orig_has_active || both_o.keys().all(|k| !orig_seeds.contains_key(k));
                    amari_used_dest = !dest_has_active || both_d.keys().all(|k| !dest_seeds.contains_key(k));
                    all_cands.extend(self.run_raptor_pass(
                        &both_o,
                        &both_d,
                        &active_trips,
                        max_tr.max(3),
                        false,
                        &soft_av,
                        0.0,
                        orig_coord,
                        dest_coord,
                        orig_matched.as_deref(),
                        dest_matched.as_deref(),
                    ));
                }
                if all_cands.is_empty() {
                    if let Some((best_d, best_s)) = self
                        .stops
                        .values()
                        .filter(|s| amari_brt_stop_ids.contains(s.stop_id.as_str()))
                        .map(|s| (haversine_m(orig_coord[1], orig_coord[0], s.lat, s.lon), s))
                        .min_by(|a, b| a.0.total_cmp(&b.0))
                    {
                        amari_single_stop_note = Some(format!(
                            "Regular daytime buses ended ({}). Closest active AMARI stop is {} ({:.1} km away).",
                            query_hhmm,
                            best_s.name,
                            best_d * 1.25 / 1000.0
                        ));
                    }
                }
            }
        }

        let excl: HashSet<Vec<String>> = opts
            .exclude_combos
            .iter()
            .map(|c| c.iter().map(|s| s.to_lowercase()).collect())
            .collect();

        let mut by_sig: HashMap<Vec<(String, String, String)>, (f64, RouteOption)> = HashMap::new();
        let best_raw_min = all_cands
            .iter()
            .map(|(_, j)| j.est_total_min)
            .min()
            .unwrap_or(60);
        let fastest_fare_2027 = all_cands
            .iter()
            .min_by_key(|(_, j)| j.est_total_min)
            .map(|(_, j)| j.fare_2027_idr)
            .unwrap_or(5_000);
        let max_sane_min = if opts.prefer_seat {
            ((best_raw_min as f64) * 1.75).max(best_raw_min as f64 + 60.0) as i32
        } else {
            ((best_raw_min as f64) * 1.65).max(best_raw_min as f64 + 45.0) as i32
        };
        let max_budget_min = ((best_raw_min as f64) * 1.95).max(best_raw_min as f64 + 65.0) as i32;

        let base_fare_ref = if use_2027_tariff { 5_000 } else { 3_500 };
        for (_, mut j) in all_cands {
            j.apply_tariff_mode(use_2027_tariff);
            let is_much_cheaper = use_2027_tariff && j.est_fare_idr + 3_000 <= fastest_fare_2027;
            let sane_cap = if opts.preference == "cheapest" || is_much_cheaper {
                max_budget_min
            } else {
                max_sane_min
            };
            // Reject nonsensical detours (>1.65x fastest or >+45 min over fastest; slightly wider for 50% cheaper routes)
            if j.est_total_min > sane_cap && by_sig.len() >= 2 {
                continue;
            }
            let overlap_pen: f64 = j.legs.iter().filter(|l| soft_av.contains(&l.route.to_lowercase())).map(|_| 18.0).sum();
            let extra_fare_units = ((j.est_fare_idr - base_fare_ref).max(0) as f64) / (base_fare_ref as f64);
            // Apply strictly monotonic walk reluctance for pedestrian legs (including `Auto` up to 2.5 km,
            // preventing a 1512 m walk from getting a cheaper motorized penalty than a 101 m door-to-door
            // Metrotrans drop-off!), and a light distance tiebreaker for explicit Ride/Drive or >2.5 km AMARI legs.
            let access_pen = |w: &WalkSegment| -> f64 {
                let is_walk = opts.access_profile == AccessProfile::Walk
                    || (opts.access_profile == AccessProfile::Auto && w.walk_m <= 2500);
                if is_walk {
                    let m = w.walk_m as f64;
                    m * 0.018 + (m - 600.0).max(0.0) * 0.022
                } else {
                    w.walk_m as f64 * 0.002
                }
            };
            let walk_pen_min = j.walk_start.as_ref().map(access_pen).unwrap_or(0.0)
                + j.walk_end.as_ref().map(access_pen).unwrap_or(0.0);
            // When `prefer_seat` is active, strongly reward transferring onto long trunk legs closer to their origin terminus
            // (#1 terminus = 0, #2 CSW/ASEAN = +6m, #3+ = +6m + 22m per extra downstream stop).
            let seat_pen_min: f64 = if opts.prefer_seat {
                j.legs
                    .iter()
                    .enumerate()
                    .filter(|(li, l)| *li >= 1 && (l.est_ride_min >= 20 || l.num_stops >= 6))
                    .map(|(_, l)| {
                        let s = l.board_stop_seq.saturating_sub(1).min(12);
                        match s {
                            0 => 0.0,
                            1 => 6.0,
                            n => 6.0 + ((n - 1) as f64) * 22.0,
                        }
                    })
                    .sum()
            } else {
                0.0
            };
            let tr_weight = if opts.prefer_seat { 4.5 } else { 10.0 };
            let sc = if opts.preference == "cheapest" {
                j.est_fare_idr as f64 * 0.03 + j.est_total_min as f64 * 0.5 + j.transfers as f64 * 6.0 + walk_pen_min * 0.5 + overlap_pen * 0.5 + seat_pen_min * 0.8
            } else {
                j.est_total_min as f64 + j.transfers as f64 * tr_weight + extra_fare_units * 10.0 + walk_pen_min + overlap_pen + seat_pen_min
            };
            let sig: Vec<(String, String, String)> = j.legs.iter().map(|l| (l.route.clone(), l.board_stop.clone(), l.alight_stop.clone())).collect();
            if by_sig.get(&sig).map(|(p, _)| sc < *p).unwrap_or(true) {
                by_sig.insert(sig, (sc, j));
            }
        }

        let mut ranked: Vec<(f64, RouteOption)> = by_sig.into_values().collect();
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut chosen: Vec<RouteOption> = Vec::new();
        let mut used_keys: HashSet<Vec<String>> = HashSet::new();
        let mut used_stop_footprints: HashSet<Vec<(String, String)>> = HashSet::new();
        for (_, j) in &ranked {
            let combo: Vec<String> = j.legs.iter().map(|l| l.route.to_lowercase()).collect();
            if excl.contains(&combo) {
                continue;
            }
            // In Seat-First mode, allow the same route combo if it boards a long leg at an earlier stop
            // (e.g. 3F -> T31 at Senayan vs 3F -> 1 -> T31 at ASEAN/Blok M)!
            let dedup_key: Vec<String> = if opts.prefer_seat {
                j.legs
                    .iter()
                    .map(|l| format!("{}@{}", l.route.to_lowercase(), l.board_stop.to_lowercase()))
                    .collect()
            } else {
                combo
            };
            if used_keys.contains(&dedup_key) && !chosen.is_empty() {
                continue;
            }
            // Skip parallel-corridor clones with identical (board_stop, alight_stop) on every leg
            // (e.g. T31 -> 9A and T31 -> 9 both doing Petamburan -> Widya Chandra Telkomsel), since
            // `populate_parallel_alt_routes` already lists parallel alternatives inside Opt 1!
            let stop_fp: Vec<(String, String)> = j
                .legs
                .iter()
                .map(|l| (normalize_text(&l.board_stop), normalize_text(&l.alight_stop)))
                .collect();
            if !opts.prefer_seat && used_stop_footprints.contains(&stop_fp) && !chosen.is_empty() {
                continue;
            }
            // Skip strictly dominated alternatives (worse or equal on ALL four axes: time, transfers, fare,
            // AND total walking distance) so an option slot is never wasted on e.g. riding a parallel bus
            // one extra stop past the optimal drop-off (`9A -> Denpasar 981m` when `9 -> Widya Chandra 696m`
            // is faster, same fare, same transfers, AND a 285m shorter walk!).
            if !opts.prefer_seat {
                let j_walk = j.walk_start.as_ref().map(|w| w.walk_m).unwrap_or(0)
                    + j.walk_end.as_ref().map(|w| w.walk_m).unwrap_or(0);
                let strictly_dominated = chosen.iter().any(|c| {
                    let c_walk = c.walk_start.as_ref().map(|w| w.walk_m).unwrap_or(0)
                        + c.walk_end.as_ref().map(|w| w.walk_m).unwrap_or(0);
                    j.est_total_min >= c.est_total_min
                        && j.transfers >= c.transfers
                        && j.est_fare_idr >= c.est_fare_idr
                        && j_walk >= c_walk
                });
                if strictly_dominated {
                    continue;
                }
            }
            used_keys.insert(dedup_key);
            used_stop_footprints.insert(stop_fp);
            chosen.push(j.clone());
            if chosen.len() >= 3 {
                break;
            }
        }
        // Under 2027 tariff, if all 3 chosen options cost >= Rp 10,000 (e.g. Transjabodetabek T31)
        // while a genuinely cheaper intra-city option (<= Rp 5,000, e.g. 1A from Pantai Maju / Food Street)
        // exists in `ranked`, guarantee that cheaper option gets slot #3 so commuters immediately see the savings!
        if use_2027_tariff
            && !opts.prefer_seat
            && chosen.len() == 3
            && chosen.iter().all(|c| c.est_fare_idr >= 10_000)
        {
            if let Some((_, cheap_opt)) = ranked.iter().find(|(_, j)| {
                let combo: Vec<String> = j.legs.iter().map(|l| l.route.to_lowercase()).collect();
                !excl.contains(&combo) && j.est_fare_idr <= 5_000 && j.est_total_min <= max_budget_min
            }) {
                chosen[2] = cheap_opt.clone();
            }
        }
        // Fallback fill if Pareto filtering left fewer than 3 options
        if chosen.len() < 3 && !chosen.is_empty() {
            for (_, j) in &ranked {
                let combo: Vec<String> = j.legs.iter().map(|l| l.route.to_lowercase()).collect();
                if excl.contains(&combo) {
                    continue;
                }
                let dedup_key: Vec<String> = if opts.prefer_seat {
                    j.legs.iter().map(|l| format!("{}@{}", l.route.to_lowercase(), l.board_stop.to_lowercase())).collect()
                } else {
                    combo
                };
                if used_keys.contains(&dedup_key) {
                    continue;
                }
                let stop_fp: Vec<(String, String)> = j
                    .legs
                    .iter()
                    .map(|l| (normalize_text(&l.board_stop), normalize_text(&l.alight_stop)))
                    .collect();
                if !opts.prefer_seat && used_stop_footprints.contains(&stop_fp) {
                    continue;
                }
                used_keys.insert(dedup_key);
                used_stop_footprints.insert(stop_fp);
                chosen.push(j.clone());
                if chosen.len() >= 3 {
                    break;
                }
            }
        }
        if chosen.is_empty() {
            for (_, j) in ranked.into_iter().take(3) {
                chosen.push(j);
            }
        }
        for (i, o) in chosen.iter_mut().enumerate() {
            o.option = i + 1;
            self.populate_parallel_alt_routes(o, &active_trips);
            if let Some(ws) = &mut o.walk_start {
                let straight_m = haversine_m(ws.from_coord[1], ws.from_coord[0], ws.to_coord[1], ws.to_coord[0]);
                let eff_p = opts.access_profile.resolve_for_distance(straight_m);
                ws.access_mode = eff_p.as_str().to_string();
                let cached = orig_street_cache.get(&coord_key(ws.to_coord)).cloned().or_else(|| {
                    if straight_m > 35.0 {
                        self.street_router
                            .as_ref()
                            .and_then(|sr| sr.route_access(ws.from_coord, ws.to_coord, eff_p))
                            .map(|r| (eff_p, r))
                    } else {
                        None
                    }
                });
                if let Some((p, sr_res)) = cached {
                    let old_min = ws.walk_min;
                    ws.access_mode = p.as_str().to_string();
                    ws.walk_m = sr_res.distance_m;
                    ws.walk_min = ((sr_res.duration_sec as f64) / 60.0).round().max(1.0) as i32;
                    ws.polyline = sr_res.polyline;
                    o.est_total_min = (o.est_total_min + ws.walk_min - old_min).max(1);
                }
                if amari_used_orig {
                    ws.label = "Nearest AMARI stop".to_string();
                }
            }
            if let Some(we) = &mut o.walk_end {
                let straight_m = haversine_m(we.from_coord[1], we.from_coord[0], we.to_coord[1], we.to_coord[0]);
                let eff_p = opts.access_profile.resolve_for_distance(straight_m);
                we.access_mode = eff_p.as_str().to_string();
                let cached = dest_street_cache.get(&coord_key(we.from_coord)).cloned().or_else(|| {
                    if straight_m > 35.0 {
                        self.street_router
                            .as_ref()
                            .and_then(|sr| sr.route_access(we.from_coord, we.to_coord, eff_p))
                            .map(|r| (eff_p, r))
                    } else {
                        None
                    }
                });
                if let Some((p, sr_res)) = cached {
                    let old_min = we.walk_min;
                    we.access_mode = p.as_str().to_string();
                    we.walk_m = sr_res.distance_m;
                    we.walk_min = ((sr_res.duration_sec as f64) / 60.0).round().max(1.0) as i32;
                    we.polyline = sr_res.polyline;
                    o.est_total_min = (o.est_total_min + we.walk_min - old_min).max(1);
                }
                if amari_used_dest {
                    we.label = "Nearest AMARI stop".to_string();
                }
            }
        }

        let fallback_warning = if !chosen.is_empty() && (amari_used_orig || amari_used_dest) {
            let opt0 = &chosen[0];
            let fmt_leg = |w: &WalkSegment| {
                let d = if w.walk_m >= 1000 { format!("{:.1} km", w.walk_m as f64 / 1000.0) } else { format!("{} m", w.walk_m) };
                let p = AccessProfile::from_str_lossy(&w.access_mode);
                if p == AccessProfile::Auto {
                    d
                } else {
                    format!("{d} · {}", p.short_label())
                }
            };
            match (amari_used_orig, amari_used_dest) {
                (true, true) => {
                    let s1 = opt0.legs.first().map(|l| l.board_stop.as_str()).unwrap_or("AMARI");
                    let d1 = opt0.walk_start.as_ref().map(fmt_leg).unwrap_or_default();
                    let s2 = opt0.legs.last().map(|l| l.alight_stop.as_str()).unwrap_or("AMARI");
                    let d2 = opt0.walk_end.as_ref().map(fmt_leg).unwrap_or_default();
                    Some(format!("AMARI ({query_hhmm}): {s1} ({d1}) → {s2} ({d2})."))
                }
                (true, false) => {
                    let s1 = opt0.legs.first().map(|l| l.board_stop.as_str()).unwrap_or("AMARI");
                    let d1 = opt0.walk_start.as_ref().map(fmt_leg).unwrap_or_default();
                    Some(format!("AMARI ({query_hhmm}): best stop from {orig_name} is {s1} ({d1})."))
                }
                (false, true) => {
                    let s2 = opt0.legs.last().map(|l| l.alight_stop.as_str()).unwrap_or("AMARI");
                    let d2 = opt0.walk_end.as_ref().map(fmt_leg).unwrap_or_default();
                    Some(format!("AMARI ({query_hhmm}): best stop to {dest_name} is {s2} ({d2})."))
                }
                (false, false) => None,
            }
        } else {
            amari_single_stop_note
        };

        RouteResponse {
            status: if chosen.is_empty() { "no_route" } else { "ok" }.to_string(),
            origin: orig_name,
            destination: dest_name,
            waypoints: vec![],
            origin_coord: orig_coord,
            destination_coord: dest_coord,
            query_time: query_hhmm,
            warning: fallback_warning,
            candidates: vec![],
            options: chosen,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }
    }

    /// Chained multi-stop routing (`A -> B -> C [-> D ...]`) in a single offline request.
    /// Routes each consecutive segment with advancing WIB departure time and stitches them
    /// into unified `RouteOption`s with explicit `"waypoint"` stopover markers.
    pub fn find_multi_route(&self, waypoints: &[String], opts: &RouteQueryOptions) -> RouteResponse {
        let t0 = Instant::now();
        if waypoints.len() < 2 {
            return RouteResponse {
                status: "not_found".to_string(),
                origin: waypoints.first().cloned().unwrap_or_default(),
                destination: String::new(),
                waypoints: vec![],
                origin_coord: [106.827, -6.195],
                destination_coord: [106.827, -6.195],
                query_time: parse_time_str(opts.time_str.as_deref()).1,
                warning: Some("Need at least 2 places for a route.".to_string()),
                candidates: vec![],
                options: vec![],
                elapsed_ms: 0.0,
            };
        }
        if waypoints.len() == 2 {
            return self.find_route(&waypoints[0], &waypoints[1], opts);
        }

        let capped = &waypoints[..waypoints.len().min(5)];
        let (mut cur_sec, start_hhmm) = parse_time_str(opts.time_str.as_deref());
        let mut segs: Vec<RouteResponse> = Vec::with_capacity(capped.len() - 1);

        for i in 0..(capped.len() - 1) {
            let mut seg_opts = opts.clone();
            seg_opts.time_str = Some(format!("{:02}:{:02}", (cur_sec / 3600) % 24, (cur_sec % 3600) / 60));
            // Do not pass full multi-stop exclude_combos into individual segments
            seg_opts.exclude_combos.clear();
            let seg = self.find_route(&capped[i], &capped[i + 1], &seg_opts);
            if seg.status != "ok" || seg.options.is_empty() {
                return RouteResponse {
                    status: seg.status,
                    origin: segs.first().map(|s| s.origin.clone()).unwrap_or_else(|| capped[0].clone()),
                    destination: capped.last().cloned().unwrap_or_default(),
                    waypoints: vec![],
                    origin_coord: segs.first().map(|s| s.origin_coord).unwrap_or(seg.origin_coord),
                    destination_coord: seg.destination_coord,
                    query_time: start_hhmm,
                    warning: Some(seg.warning.unwrap_or_else(|| {
                        format!("Could not route segment '{}' → '{}'.", capped[i], capped[i + 1])
                    })),
                    candidates: seg.candidates,
                    options: vec![],
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                };
            }
            cur_sec += seg.options[0].est_total_min * 60 + 300;
            segs.push(seg);
        }

        let mut wp_names: Vec<String> = Vec::with_capacity(segs.len() + 1);
        wp_names.push(segs[0].origin.clone());
        for s in &segs {
            wp_names.push(s.destination.clone());
        }

        // Build up to 3 distinct stitched combinations across segments
        let mut index_plans: Vec<Vec<usize>> = vec![vec![0; segs.len()]];
        for s_idx in (0..segs.len()).rev() {
            if segs[s_idx].options.len() > 1 {
                let mut plan = vec![0; segs.len()];
                plan[s_idx] = 1;
                if !index_plans.contains(&plan) {
                    index_plans.push(plan);
                }
            }
        }
        for s_idx in (0..segs.len()).rev() {
            if segs[s_idx].options.len() > 2 && index_plans.len() < 4 {
                let mut plan = vec![0; segs.len()];
                plan[s_idx] = 2;
                if !index_plans.contains(&plan) {
                    index_plans.push(plan);
                }
            }
        }

        let excl: HashSet<Vec<String>> = opts
            .exclude_combos
            .iter()
            .map(|c| c.iter().map(|r| r.to_lowercase()).collect())
            .collect();

        let stitch_plan = |plan: &[usize]| -> RouteOption {
            let mut legs: Vec<RouteLeg> = Vec::new();
            let mut transfers_detail: Vec<TransferDetail> = Vec::new();
            let mut total_min = 0i32;
            let mut total_fare = 0i64;

            for (si, seg) in segs.iter().enumerate() {
                let opt = &seg.options[plan[si].min(seg.options.len() - 1)];
                let leg_offset = legs.len();
                total_min += opt.est_total_min;
                total_fare += opt.est_fare_idr;

                if si > 0 && !legs.is_empty() && !opt.legs.is_empty() {
                    let prev_leg = legs.last().unwrap();
                    let next_leg = &opt.legs[0];
                    let prev_end = prev_leg.alight_coord;
                    let next_start = next_leg.board_coord;
                    let wm = haversine_m(prev_end[1], prev_end[0], next_start[1], next_start[0]).round() as i32;
                    let wmin = if wm > 30 { ((wm as f64 / 72.0).ceil() as i32).max(1) } else { 0 };
                    let stopover_name = segs[si - 1].destination.clone();
                    let note = if wm > 35 {
                        format!("walk {} m to {} → {}", wm, next_leg.board_stop, seg.destination)
                    } else {
                        format!("continue → {}", seg.destination)
                    };
                    transfers_detail.push(TransferDetail {
                        after_leg: leg_offset,
                        from_stop: stopover_name,
                        to_stop: next_leg.board_stop.clone(),
                        from_stop_type: prev_leg.alight_stop_type.clone(),
                        to_stop_type: next_leg.board_stop_type.clone(),
                        walk_m: wm,
                        walk_min: wmin,
                        transfer_type: "waypoint".to_string(),
                        tap_note: note,
                        from_coord: segs[si - 1].destination_coord,
                        to_coord: next_start,
                    });
                }

                for l in &opt.legs {
                    legs.push(l.clone());
                }
                for td in &opt.transfers_detail {
                    let mut shifted = td.clone();
                    shifted.after_leg += leg_offset;
                    transfers_detail.push(shifted);
                }
            }

            let walk_start = segs[0].options[plan[0].min(segs[0].options.len() - 1)].walk_start.clone();
            let last_i = segs.len() - 1;
            let walk_end = segs[last_i].options[plan[last_i].min(segs[last_i].options.len() - 1)].walk_end.clone();
            let total_fare_2026: i64 = segs
                .iter()
                .enumerate()
                .map(|(si, seg)| {
                    let o = &seg.options[plan[si].min(seg.options.len() - 1)];
                    if o.fare_2026_idr > 0 { o.fare_2026_idr } else { o.est_fare_idr }
                })
                .sum();
            let fare_2026_note = Some(format!(
                "Multi-stop ({} segments: {}). Est. total {}.",
                segs.len(),
                wp_names.join(" → "),
                fmt_idr_dot(total_fare_2026)
            ));
            let s27 = compute_tariff_2027(&legs);
            let mut stitched = RouteOption {
                option: 1,
                transfers: legs.len().saturating_sub(1),
                est_total_min: total_min,
                est_fare_idr: total_fare,
                fare_note: fare_2026_note.clone(),
                fare_2026_idr: total_fare_2026,
                fare_2026_note,
                fare_2027_idr: s27.net_fare_idr,
                fare_2027: Some(s27),
                walk_start,
                legs,
                transfers_detail,
                walk_end,
            };
            stitched.apply_tariff_mode(opts.tariff_mode.is_2027_effective());
            stitched
        };

        let mut all_opts: Vec<RouteOption> = Vec::new();
        let mut seen_combos: HashSet<Vec<String>> = HashSet::new();
        for plan in &index_plans {
            let opt = stitch_plan(plan);
            let combo: Vec<String> = opt.legs.iter().map(|l| l.route.to_lowercase()).collect();
            if seen_combos.insert(combo) {
                all_opts.push(opt);
            }
        }

        let mut chosen: Vec<RouteOption> = all_opts
            .iter()
            .filter(|o| {
                let c: Vec<String> = o.legs.iter().map(|l| l.route.to_lowercase()).collect();
                !excl.contains(&c)
            })
            .take(3)
            .cloned()
            .collect();
        if chosen.is_empty() {
            chosen = all_opts.into_iter().take(3).collect();
        }
        for (i, o) in chosen.iter_mut().enumerate() {
            o.option = i + 1;
        }

        let seg_warnings: Vec<String> = segs.iter().filter_map(|s| s.warning.clone()).collect();
        RouteResponse {
            status: "ok".to_string(),
            origin: segs[0].origin.clone(),
            destination: segs.last().unwrap().destination.clone(),
            waypoints: wp_names,
            origin_coord: segs[0].origin_coord,
            destination_coord: segs.last().unwrap().destination_coord,
            query_time: start_hhmm,
            warning: if seg_warnings.is_empty() { None } else { Some(seg_warnings.join(" ")) },
            candidates: vec![],
            options: chosen,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }
    }

    /// Populate `alt_routes` on each leg with other active routes that directly serve the exact same
    /// `board_stop -> alight_stop` segment in similar time (e.g. `3F`, `9E`, `9` alongside `9A` on
    /// `Tanjung Duren Arah Timur -> Petamburan`) so commuters know every equivalent bus at that halte.
    fn populate_parallel_alt_routes(&self, opt: &mut RouteOption, active_trips: &HashMap<String, i32>) {
        for leg in &mut opt.legs {
            let b_norm = normalize_text(&leg.board_stop);
            let a_norm = normalize_text(&leg.alight_stop);
            let Some(b_sids) = self.stops_by_norm.get(&b_norm) else { continue };
            let Some(a_sids) = self.stops_by_norm.get(&a_norm) else { continue };
            let a_set: HashSet<&String> = a_sids.iter().collect();
            let max_sec = (leg.est_ride_min.max(1) as i32) * 60 + 600;
            let mut found: Vec<(i32, String)> = Vec::new();
            let mut seen: HashSet<String> = HashSet::new();
            seen.insert(leg.route.to_lowercase());
            for b_sid in b_sids {
                let Some(tids) = self.stop_trips.get(b_sid) else { continue };
                for tid in tids {
                    if !active_trips.contains_key(tid) {
                        continue;
                    }
                    let trip = &self.trips[tid];
                    let route = &self.routes[&trip.route_id];
                    if route.mode != leg.mode {
                        continue;
                    }
                    let key = route.short_name.to_lowercase();
                    if seen.contains(&key) {
                        continue;
                    }
                    let Some(t_stops) = self.trip_stops.get(tid) else { continue };
                    let mut b_dep: Option<(usize, i32)> = None;
                    for (idx, (sid, arr_s, dep_s)) in t_stops.iter().enumerate() {
                        if sid == b_sid && b_dep.is_none() {
                            b_dep = Some((idx, *dep_s));
                        } else if let Some((bi, bd)) = b_dep {
                            if a_set.contains(sid) && idx > bi {
                                let ride = (*arr_s - bd).max(0);
                                if ride <= max_sec {
                                    seen.insert(key);
                                    found.push((ride, route.short_name.clone()));
                                }
                                break;
                            }
                        }
                    }
                }
            }
            found.sort_by_key(|(ride, _)| *ride);
            leg.alt_routes = found.into_iter().take(4).map(|(_, r)| r).collect();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tanjung_duren_to_pik2_shows_3f_9e_and_seat_first_early_boarding() {
        let db = Path::new("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/data/tj_offline.db");
        if !db.exists() {
            return;
        }
        let router = TransitRouter::open(db).expect("open db");

        // 1) Normal Tanjung Duren -> PIK 2: should show multiple options including 3F / 9E AND parallel alt_routes!
        let opts = RouteQueryOptions {
            time_str: Some("10:00".to_string()),
            ..Default::default()
        };
        let res = router.find_route("Tanjung Duren", "PIK 2", &opts);
        assert_eq!(res.status, "ok");
        println!("=== Tanjung Duren -> PIK 2 (Normal) ===");
        for o in &res.options {
            let s: Vec<String> = o
                .legs
                .iter()
                .map(|l| format!("{}(alt={:?}, seq=#{}: {}->{})", l.route, l.alt_routes, l.board_stop_seq, l.board_stop, l.alight_stop))
                .collect();
            println!("  Opt {}: {}m Rp{} | {}", o.option, o.est_total_min, o.est_fare_idr, s.join(" -> "));
        }
        assert!(res.options.len() >= 2, "expected multiple route options");
        let mentions_3f_or_9e = res.options.iter().any(|o| {
            o.legs.iter().any(|l| {
                l.route == "3F"
                    || l.route == "9E"
                    || l.alt_routes.iter().any(|a| a == "3F" || a == "9E")
            })
        });
        assert!(mentions_3f_or_9e, "expected 3F or 9E to be suggested for Tanjung Duren -> PIK 2");

        // 2) Seat-First Tanjung Duren -> PIK 2: should prefer boarding T31 closer to Blok M / ASEAN / Senayan!
        let seat_opts = RouteQueryOptions {
            time_str: Some("10:00".to_string()),
            prefer_seat: true,
            ..Default::default()
        };
        let res_seat = router.find_route("Tanjung Duren", "PIK 2", &seat_opts);
        assert_eq!(res_seat.status, "ok");
        println!("=== Tanjung Duren -> PIK 2 (Seat First / Early Board) ===");
        for o in &res_seat.options {
            let s: Vec<String> = o
                .legs
                .iter()
                .map(|l| format!("{}(seq=#{}: {}->{})", l.route, l.board_stop_seq, l.board_stop, l.alight_stop))
                .collect();
            println!("  Opt {}: {}m Rp{} | {}", o.option, o.est_total_min, o.est_fare_idr, s.join(" -> "));
        }
        let normal_t31_seq = res.options[0].legs.iter().find(|l| l.route == "T31").map(|l| l.board_stop_seq).unwrap_or(99);
        let seat_t31_seq = res_seat.options[0].legs.iter().find(|l| l.route == "T31").map(|l| l.board_stop_seq).unwrap_or(99);
        println!("T31 board_stop_seq: normal=#{normal_t31_seq} vs seat_first=#{seat_t31_seq}");
        assert!(seat_t31_seq < normal_t31_seq, "expected seat_first to board T31 earlier than normal");

        // 3) Seat-First Layur -> PIK 2: should prefer boarding T31 at Blok M (#1) or ASEAN/CSW (#2)!
        let res_layur = router.find_route("Halte Layur", "PIK 2", &seat_opts);
        assert_eq!(res_layur.status, "ok");
        println!("=== Halte Layur -> PIK 2 (Seat First / Early Board) ===");
        for o in &res_layur.options {
            let s: Vec<String> = o
                .legs
                .iter()
                .map(|l| format!("{}(seq=#{}: {}->{})", l.route, l.board_stop_seq, l.board_stop, l.alight_stop))
                .collect();
            println!("  Opt {}: {}m Rp{} | {}", o.option, o.est_total_min, o.est_fare_idr, s.join(" -> "));
        }
        let layur_t31_seq = res_layur.options[0].legs.iter().find(|l| l.route == "T31").map(|l| l.board_stop_seq).unwrap_or(99);
        assert!(layur_t31_seq <= 2, "expected Layur->PIK2 seat_first to board T31 at Blok M (#1) or ASEAN/CSW (#2), got #{layur_t31_seq}");
    }

    #[test]
    fn prefers_closer_shelter_pik2_over_mega_kuningan() {
        let db = Path::new("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/data/tj_offline.db");
        if !db.exists() {
            return;
        }
        let router = TransitRouter::open(db).expect("open db");
        let opts = RouteQueryOptions {
            time_str: Some("16:04".to_string()),
            ..Default::default()
        };

        // 1) Explicit Tokyo Riverside Selatan -> Velbak
        let res1 = router.find_route("Tokyo Riverside Selatan", "Velbak", &opts);
        assert_eq!(res1.status, "ok");
        let opt1 = &res1.options[0];
        println!(
            "Stop origin: walk={:?} board={} route={}",
            opt1.walk_start.as_ref().map(|w| w.walk_m),
            opt1.legs[0].board_stop,
            opt1.legs[0].route
        );
        assert_eq!(opt1.legs[0].board_stop, "Shelter PIK 2");

        // 2) True GPS inside Tokyo Riverside Apartments -> Velbak
        let res2 = router.find_route("@gps:-6.0405,106.6928|Tokyo Riverside Selatan", "Velbak", &opts);
        assert_eq!(res2.status, "ok");
        let opt2 = &res2.options[0];
        println!(
            "GPS origin ({}): walk={:?} board={} route={}",
            res2.origin,
            opt2.walk_start.as_ref().map(|w| w.walk_m),
            opt2.legs[0].board_stop,
            opt2.legs[0].route
        );
        assert_eq!(opt2.legs[0].board_stop, "Shelter PIK 2");
        assert!(opt2.walk_start.as_ref().unwrap().walk_m < 450);

        // 3) Tokyo Riverside Selatan -> Stasiun Gondangdia
        let res3 = router.find_route("Tokyo Riverside Selatan", "Stasiun Gondangdia", &opts);
        assert_eq!(res3.status, "ok");
        println!(
            "Gondangdia: walk={:?} board={} route={}",
            res3.options[0].walk_start.as_ref().map(|w| w.walk_m),
            res3.options[0].legs[0].board_stop,
            res3.options[0].legs[0].route
        );
        assert_eq!(res3.options[0].legs[0].board_stop, "Shelter PIK 2");
    }

    #[test]
    fn test_amari_closest_stop_night_fallback() {
        let db = Path::new("/home/debian/.gemini/antigravity-cli/scratch/jakoffline-rs/android/app/src/main/assets/tj_offline.db");
        if !db.is_file() {
            return;
        }
        let router = TransitRouter::open(db).expect("load db");
        for tm in ["22:30", "01:30"] {
            let mut opts = RouteQueryOptions::default();
            opts.time_str = Some(tm.to_string());
            for (o, d) in [
                ("Halte Layur", "PIK 2"),
                ("PIK 2", "Blok M"),
                ("Tanjung Duren", "PIK 2"),
            ] {
                let res = router.find_route(o, d, &opts);
                let legs: Vec<String> = res
                    .options
                    .first()
                    .map(|opt| opt.legs.iter().map(|l| format!("{}({}->{})", l.route, l.board_stop, l.alight_stop)).collect())
                    .unwrap_or_default();
                println!("[{tm}] {o} -> {d}: status={} warn={:?} legs={}", res.status, res.warning, legs.join(" -> "));
                assert_eq!(res.status, "ok", "AMARI fallback failed for {o} -> {d} at {tm}");
                assert!(!res.options.is_empty());
                assert!(res.warning.as_deref().is_some_and(|w| w.contains("AMARI")));
            }
            let multi = router.find_multi_route(
                &["PIK 2".to_string(), "Senayan".to_string(), "Manggarai".to_string()],
                &opts,
            );
            println!("[{tm}] MULTI PIK 2->Senayan->Manggarai: status={} warn={:?} legs={}",
                multi.status,
                multi.warning,
                multi.options.first().map(|o| o.legs.iter().map(|l| l.route.as_str()).collect::<Vec<_>>().join(" -> ")).unwrap_or_default()
            );
            assert_eq!(multi.status, "ok");
        }
    }

    #[test]
    fn test_specific_venue_beats_area_and_no_generic_plaza_hijack() {
        let db = Path::new("/home/debian/.gemini/antigravity-cli/scratch/jakoffline-rs/android/app/src/main/assets/tj_offline.db");
        if !db.is_file() {
            return;
        }
        let router = TransitRouter::open(db).expect("load db");
        let opts = RouteQueryOptions {
            time_str: Some("18:40".to_string()),
            ..Default::default()
        };

        // 1. Buddha Tzu Chi -> pasir putih pik 2 MUST alight at Pantai Pasir Putih (NOT Shelter PIK 2!)
        let r1 = router.find_route("@gps:-6.1080,106.7394|Buddha Tzu Chi", "pasir putih pik 2", &opts);
        println!("pasir putih pik 2 => dest={} | opt0={:?}", r1.destination, r1.options.first().map(|o| o.legs.iter().map(|l| format!("{}({}->{})", l.route, l.board_stop, l.alight_stop)).collect::<Vec<_>>()));
        assert_eq!(r1.status, "ok");
        assert!(r1.destination.to_lowercase().contains("pasir putih"), "got dest={}", r1.destination);
        let alight1 = &r1.options[0].legs.last().unwrap().alight_stop;
        assert!(alight1.to_lowercase().contains("pasir putih"), "should alight at Pantai Pasir Putih, got {alight1}");

        // 2. Opposite direction: Shelter PIK 2 -> pasir putih pik 2 alights at Marketing Gallery (110 m across street) or Pantai Pasir Putih 1
        let r2 = router.find_route("Shelter PIK 2", "pasir putih pik 2", &opts);
        println!("Shelter PIK 2 -> pasir putih pik 2 => dest={} | opt0={:?}", r2.destination, r2.options.first().map(|o| o.legs.iter().map(|l| format!("{}({}->{})", l.route, l.board_stop, l.alight_stop)).collect::<Vec<_>>()));
        assert_eq!(r2.status, "ok");
        let alight2 = r2.options[0].legs.last().unwrap().alight_stop.to_lowercase();
        assert!(
            alight2.contains("pasir putih") || alight2.contains("marketing gallery"),
            "should alight right at Pantai Pasir Putih (or opposite stop Marketing Gallery), got {alight2}"
        );

        // 3. Other "<specific stop> pik 2" queries MUST NOT be hijacked by POI "PIK 2" (Shelter PIK 2)
        for (q, must_contain) in [
            ("aloha pik 2", "aloha"),
            ("menara syariah pik 2", "menara syariah"),
            ("san antonio pik 2", "san antonio"),
            ("sedayu watertown pik 2", "sedayu watertown"),
            ("thamrin cbd pik 2", "thamrin cbd"),
            ("spring ville pik 2", "spring ville"),
            ("tokyo riverside pik 2", "tokyo riverside"),
        ] {
            let r = router.find_route("Blok M", q, &opts);
            println!("Blok M -> {q} => dest={}", r.destination);
            assert_eq!(r.status, "ok", "failed for {q}");
            assert!(
                r.destination.to_lowercase().contains(must_contain),
                "query '{q}' hijacked to '{}' instead of '{must_contain}'",
                r.destination
            );
        }

        // 4. Ratu Plaza & Ratu Plaza Senayan MUST resolve to Ratu Plaza (near Bundaran Senayan, NEVER Manggarai!)
        for q in ["ratu plaza senayan", "ratu plaza"] {
            let r = router.find_route("@gps:-6.1080,106.7394|Buddha Tzu Chi", q, &opts);
            println!("Buddha Tzu Chi -> {q} => dest={} | opt0={:?}", r.destination, r.options.first().map(|o| o.legs.iter().map(|l| format!("{}({}->{})", l.route, l.board_stop, l.alight_stop)).collect::<Vec<_>>()));
            assert_eq!(r.status, "ok");
            assert_eq!(r.destination, "Ratu Plaza");
            assert!(!r.options[0].legs.last().unwrap().alight_stop.to_lowercase().contains("manggarai"));
        }

        // 5. Unknown "<nonsense> plaza" MUST NOT falsely match "Plaza St. Manggarai" on generic word "plaza"!
        let r_bad = router.find_route("Blok M", "xyzfoobar plaza", &opts);
        println!("Blok M -> xyzfoobar plaza => status={} dest={}", r_bad.status, r_bad.destination);
        assert_ne!(r_bad.status, "ok", "generic word 'plaza' should never falsely match '{}'", r_bad.destination);
    }

    #[test]
    fn test_95k_overture_osm_gazetteer_fts5_queries() {
        let db = Path::new("/home/debian/.gemini/antigravity-cli/scratch/jakoffline-rs/android/app/src/main/assets/tj_offline.db");
        if !db.is_file() {
            return;
        }
        let t_open = Instant::now();
        let router = TransitRouter::open(db).expect("load db");
        let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
        println!("TransitRouter::open (with {} gazetteer POIs) took {:.1} ms", router.gazetteer_count, open_ms);
        if router.gazetteer_count == 0 {
            return;
        }
        assert!(router.gazetteer_count >= 50_000);

        let opts = RouteQueryOptions {
            time_str: Some("14:00".to_string()),
            ..Default::default()
        };
        let venues = [
            "Menara BCA",
            "Menara Astra",
            "Wisma 46",
            "Treasury Tower",
            "RS Pondok Indah",
            "Living World Alam Sutera",
            "Bintaro Jaya Xchange",
            "Museum MACAN",
            "Perpustakaan Nasional",
            "Hotel Mulia Senayan",
            "Fairmont Jakarta",
            "Pasar Santa",
            "Supermal Karawaci",
            "Universitas Trisakti",
            "Ratu Plaza",
            "pasir putih pik 2",
        ];
        let mut ok_count = 0usize;
        for v in venues {
            let t0 = Instant::now();
            let res = router.find_route("Blok M", v, &opts);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let legs = res.options.first().map(|o| {
                o.legs.iter().map(|l| format!("{}({}->{})", l.route, l.board_stop, l.alight_stop)).collect::<Vec<_>>().join(" -> ")
            }).unwrap_or_default();
            println!("  [{:4.1} ms] Blok M -> {:26} => {:34} | {}", ms, v, res.destination, legs);
            if res.status == "ok" {
                ok_count += 1;
            }
        }
        assert_eq!(ok_count, venues.len(), "All 16 real Jakarta venues should resolve & route cleanly!");
    }

    #[test]
    fn lotte_mall_jakarta_includes_front_door_metrotrans() {
        let db = Path::new("/home/debian/.gemini/antigravity-cli/scratch/jakoffline-rs/android/app/src/main/assets/tj_offline.db");
        if !db.exists() {
            return;
        }
        let router = TransitRouter::open(db).expect("load db");
        let opts = RouteQueryOptions {
            time_str: Some("13:30".to_string()),
            ..Default::default()
        };
        let res = router.find_route("Tokyo Riverside Selatan", "Lotte Mall Jakarta", &opts);
        assert_eq!(res.status, "ok");
        println!("STATUS: {} ({} -> {})", res.status, res.origin, res.destination);
        for o in &res.options {
            let legs = o.legs.iter().map(|l| format!("{}({}->{}, {}m)", l.route, l.board_stop, l.alight_stop, l.est_ride_min)).collect::<Vec<_>>().join(" + ");
            let we = o.walk_end.as_ref().map(|w| format!("{}m/{}min", w.walk_m, w.walk_min)).unwrap_or_else(|| "0m".into());
            println!("  Opt {}: {}m Rp{} tr={} walk_end={} | {}", o.option, o.est_total_min, o.est_fare_idr, o.transfers, we, legs);
        }
        let has_front_metrotrans = res.options.iter().any(|o| {
            let uses_satrio_bus = o.legs.iter().any(|l| matches!(l.route.as_str(), "6D" | "5F" | "6K"));
            let close_drop = o.walk_end.as_ref().map(|w| w.walk_m <= 200).unwrap_or(true);
            uses_satrio_bus && close_drop
        });
        assert!(has_front_metrotrans, "Expected front-door Metrotrans (6D/5F/6K) dropping within 200m of Lotte Mall Jakarta!");
        let has_6d_single_transfer = res.options.iter().any(|o| {
            o.legs.iter().any(|l| l.route == "6D") && o.transfers <= 1
        });
        assert!(has_6d_single_transfer, "Expected 1-transfer T31 -> 6D Metrotrans option for Lotte Mall Jakarta!");
    }

    #[test]
    fn official_jan_2_2027_tariff_simulator_parity() {
        let mk_leg = |mode: &str, route: &str, category: &str, num_stops: usize, dist_km: f64| RouteLeg {
            route: route.to_string(),
            route_name: String::new(),
            category: category.to_string(),
            mode: mode.to_string(),
            color: String::new(),
            headsign: String::new(),
            board_stop: "A".to_string(),
            alight_stop: "B".to_string(),
            board_stop_type: String::new(),
            alight_stop_type: String::new(),
            num_stops,
            est_ride_min: 15,
            fare_idr: 3500,
            coords: vec![],
            board_coord: [106.82, -6.20],
            alight_coord: [106.82, -6.22],
            board_stop_seq: 1,
            alt_routes: vec![],
            dist_km,
        };

        // 1. Mikrotrans alone -> Rp 2,000
        let s = compute_tariff_2027(&[mk_leg("tj", "JAK.48A", "Mikrotrans", 6, 3.2)]);
        assert_eq!(s.net_fare_idr, 2_000);

        // 2. Mikrotrans -> TJ BRT -> 3h intramoda cap Rp 5,000
        let s = compute_tariff_2027(&[
            mk_leg("tj", "JAK.48A", "Mikrotrans", 5, 3.0),
            mk_leg("tj", "9A", "BRT", 6, 8.0),
        ]);
        assert_eq!(s.net_fare_idr, 5_000);
        assert_eq!(s.savings_idr, 2_000);

        // 3. BRT -> Non-BRT/Metrotrans (9A -> 6D) -> 3h intramoda cap Rp 5,000 (was Rp 7,000 in 2026!)
        let s = compute_tariff_2027(&[
            mk_leg("tj", "9A", "BRT", 5, 6.0),
            mk_leg("tj", "6D", "Angkutan Umum Integrasi", 8, 5.0),
        ]);
        assert_eq!(s.net_fare_idr, 5_000);
        assert_eq!(s.savings_idr, 5_000);

        // 4. Transjabodetabek (T31) + Metrotrans (6D) -> 3h intramoda cap Rp 10,000
        let s = compute_tariff_2027(&[
            mk_leg("tj", "T31", "Transjabodetabek", 16, 26.0),
            mk_leg("tj", "6D", "Angkutan Umum Integrasi", 12, 5.0),
        ]);
        assert_eq!(s.net_fare_idr, 10_000);
        assert_eq!(s.savings_idr, 5_000);

        // 5. Multimodal: Mikrotrans (3 km) + MRT (7 km) = 10 km -> 2,500 + 10*250 = Rp 5,000
        let s = compute_tariff_2027(&[
            mk_leg("tj", "JAK.01", "Mikrotrans", 5, 3.0),
            mk_leg("mrt", "MRT-NS", "MRT", 5, 7.0),
        ]);
        assert_eq!(s.net_fare_idr, 5_000);

        // 6. Multimodal long-distance: T31 (26 km) + MRT (8 km) = 34 km -> capped at Rp 10,000
        let s = compute_tariff_2027(&[
            mk_leg("tj", "T31", "Transjabodetabek", 16, 26.0),
            mk_leg("mrt", "MRT-NS", "MRT", 6, 8.0),
        ]);
        assert_eq!(s.net_fare_idr, 10_000);

        // 7. Multimodal cashback: MRT (12 stops = Rp 14,000, 10 km) + TJ (4 km) = 14 km -> Rp 6,000 + Rp 8,000 cashback!
        let s = compute_tariff_2027(&[
            mk_leg("mrt", "MRT-NS", "MRT", 12, 10.0),
            mk_leg("tj", "1", "BRT", 4, 4.0),
        ]);
        assert_eq!(s.net_fare_idr, 6_000);
        assert_eq!(s.cashback_idr, 8_000);

        // 8. Royaltrans excluded from JakLingko cap (separate Rp 20,000)
        let s = compute_tariff_2027(&[
            mk_leg("tj", "1K", "Royaltrans", 8, 18.0),
            mk_leg("tj", "1", "BRT", 4, 3.0),
        ]);
        assert_eq!(s.net_fare_idr, 25_000);

        // 9. Verify real Lotte Mall route in 2027 Sim mode
        let db = Path::new("/home/debian/.gemini/antigravity-cli/scratch/jakoffline-rs/android/app/src/main/assets/tj_offline.db");
        if db.exists() {
            let router = TransitRouter::open(db).expect("load db");
            let opts27 = RouteQueryOptions {
                time_str: Some("13:30".to_string()),
                tariff_mode: TariffMode::Tariff2027,
                ..Default::default()
            };
            let res = router.find_route("Tokyo Riverside Selatan", "Lotte Mall Jakarta", &opts27);
            assert_eq!(res.status, "ok");
            for o in &res.options {
                println!("  [2027] Opt {}: {}m Rp{} (2026: Rp{}) | {:?}", o.option, o.est_total_min, o.est_fare_idr, o.fare_2026_idr, o.fare_note);
                assert_eq!(o.est_fare_idr, 10_000, "T31 + any TJ combo under 2027 tariff must cap at Rp 10,000!");
            }
        }
    }

    #[test]
    fn budget_2027_midpoint_simpang_empat_pantai_maju_surfaces_1a() {
        let db = Path::new("/home/debian/.gemini/antigravity-cli/scratch/jakoffline-rs/android/app/src/main/assets/tj_offline.db");
        if !db.exists() {
            return;
        }
        let router = TransitRouter::open(db).expect("load db");

        // Midpoint between Simpang Empat 1 (T31, Rp 10k) and Pantai Maju (1A Rp 5k + T31 Rp 10k)
        // Also test closer to Simpang Empat 1 (~450m from Simpang Empat, ~1.5km from Pantai Maju / ~850m from The Violin)
        for (label, origin) in [
            ("Midpoint Simpang Empat <-> Pantai Maju", "@gps:-6.090148,106.741743"),
            ("Near Simpang Empat 1 (toward Pantai Maju)", "@gps:-6.0882,106.7360"),
            ("Simpang Empat 1 exact", "Simpang Empat 1"),
        ] {
            for dest in ["Petamburan", "Balai Kota"] {
                let normal_opts = RouteQueryOptions {
                    time_str: Some("10:00".to_string()),
                    tariff_mode: TariffMode::Tariff2027,
                    ..Default::default()
                };
                let r_norm = router.find_route(origin, dest, &normal_opts);
                assert_eq!(r_norm.status, "ok");
                println!("\n=== [2027 Normal] {label} -> {dest} ===");
                for o in &r_norm.options {
                    let legs: Vec<String> = o.legs.iter().map(|l| format!("{}({}->{})", l.route, l.board_stop, l.alight_stop)).collect();
                    let w0 = o.walk_start.as_ref().map(|w| w.walk_m).unwrap_or(0);
                    println!("  Opt {}: {}m walk0={}m Rp{} | {}", o.option, o.est_total_min, w0, o.est_fare_idr, legs.join(" -> "));
                }
                assert!(
                    r_norm.options.iter().any(|o| o.est_fare_idr <= 5_000),
                    "2027 Normal from {label} -> {dest} should surface a <=Rp 5,000 intra-city (1A) option!"
                );

                let cheap_opts = RouteQueryOptions {
                    time_str: Some("10:00".to_string()),
                    tariff_mode: TariffMode::Tariff2027,
                    preference: "cheapest".to_string(),
                    ..Default::default()
                };
                let r_cheap = router.find_route(origin, dest, &cheap_opts);
                assert_eq!(r_cheap.status, "ok");
                println!("=== [2027 Cheaper] {label} -> {dest} ===");
                for o in &r_cheap.options {
                    let legs: Vec<String> = o.legs.iter().map(|l| format!("{}({}->{})", l.route, l.board_stop, l.alight_stop)).collect();
                    let w0 = o.walk_start.as_ref().map(|w| w.walk_m).unwrap_or(0);
                    println!("  Opt {}: {}m walk0={}m Rp{} | {}", o.option, o.est_total_min, w0, o.est_fare_idr, legs.join(" -> "));
                }
                assert!(
                    r_cheap.options[0].est_fare_idr <= 5_000,
                    "2027 Cheaper Opt 1 from {label} -> {dest} must be <=Rp 5,000 (got Rp {})!",
                    r_cheap.options[0].est_fare_idr
                );
            }
        }
    }

    #[test]
    fn no_same_route_uturn_jak52_tokyo_riverside_to_muara_angke() {
        let db = Path::new("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/data/tj_offline.db");
        if !db.exists() {
            return;
        }
        let router = TransitRouter::open(db).expect("open db");
        let opts = RouteQueryOptions {
            time_str: Some("10:52".to_string()),
            ..Default::default()
        };
        let res = router.find_route("Tokyo Riverside Selatan", "Muara Angke", &opts);
        assert_eq!(res.status, "ok");
        println!("=== Tokyo Riverside Selatan -> Muara Angke (10:52) ===");
        for o in &res.options {
            let legs: Vec<String> = o
                .legs
                .iter()
                .map(|l| format!("{}({} -> {}, {})", l.route, l.board_stop, l.alight_stop, l.headsign))
                .collect();
            println!("  Opt {}: {}m Rp{} | {}", o.option, o.est_total_min, o.est_fare_idr, legs.join(" || "));
        }
        for o in &res.options {
            let mut seen = HashSet::new();
            for l in &o.legs {
                assert!(
                    seen.insert(l.route.as_str()),
                    "Option {} repeats route {}! legs={:?}",
                    o.option,
                    l.route,
                    o.legs.iter().map(|x| format!("{}({}->{})", x.route, x.board_stop, x.alight_stop)).collect::<Vec<_>>()
                );
            }
        }
    }
}
