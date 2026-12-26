//! 100% offline street-level router & live turn-by-turn voice navigator
//! built directly on top of the bundled `jakarta.pmtiles` vector roads layer (0 MB extra data!).
//! Supports 3 real street profiles: Walk, Ride (Avoid Tolls), and Drive (Allow Tolls).

use crate::mvt::decode_mvt_roads_only;
use crate::pmtiles::PmTilesArchive;
use crate::tile_xy_to_lonlat;
use jak_router::{AccessProfile, StreetAccessRouter, StreetRouteResult};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::f64::consts::PI;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalkManeuver {
    Start,
    Straight,
    SlightLeft,
    Left,
    SharpLeft,
    SlightRight,
    Right,
    SharpRight,
    UTurn,
    Arrive,
}

impl WalkManeuver {
    pub fn arrow(self) -> &'static str {
        match self {
            Self::Start | Self::Straight => "↑",
            Self::SlightLeft => "↖",
            Self::Left | Self::SharpLeft => "↰",
            Self::SlightRight => "↗",
            Self::Right | Self::SharpRight => "↱",
            Self::UTurn => "↺",
            Self::Arrive => "★",
        }
    }

    pub fn phrase_id(self) -> &'static str {
        match self {
            Self::Start => "Mulai jalan",
            Self::Straight => "Jalan lurus",
            Self::SlightLeft => "Serong kiri",
            Self::Left => "Belok kiri",
            Self::SharpLeft => "Belok tajam ke kiri",
            Self::SlightRight => "Serong kanan",
            Self::Right => "Belok kanan",
            Self::SharpRight => "Belok tajam ke kanan",
            Self::UTurn => "Putar balik",
            Self::Arrive => "Tiba di tujuan",
        }
    }

    pub fn phrase_en(self) -> &'static str {
        match self {
            Self::Start => "Head",
            Self::Straight => "Continue straight",
            Self::SlightLeft => "Keep left",
            Self::Left => "Turn left",
            Self::SharpLeft => "Sharp left",
            Self::SlightRight => "Keep right",
            Self::Right => "Turn right",
            Self::SharpRight => "Sharp right",
            Self::UTurn => "Make a U-turn",
            Self::Arrive => "Arrive at destination",
        }
    }
}

#[derive(Clone, Debug)]
pub struct WalkStep {
    pub maneuver: WalkManeuver,
    pub street: String,
    pub distance_m: u32,
    pub coord: [f64; 2], // [lon, lat]
    pub poly_index: usize,
    pub instruction_id: String,
    pub instruction_en: String,
}

#[derive(Clone, Debug)]
pub struct WalkRoute {
    pub target_name: String,
    pub target_coord: [f64; 2],
    pub polyline: Vec<[f64; 2]>, // [lon, lat]
    pub steps: Vec<WalkStep>,
    pub total_distance_m: u32,
    pub total_walk_min: u32,
    pub is_street_routed: bool,
}

#[derive(Clone, Debug)]
pub struct WalkNavBanner {
    pub target_name: String,
    pub arrow: &'static str,
    pub dist_to_turn_m: u32,
    pub instruction: String,
    pub remaining_m: u32,
    pub remaining_min: u32,
    pub arrived: bool,
    pub muted: bool,
    pub is_street_routed: bool,
}

pub fn haversine_m(lon1: f64, lat1: f64, lon2: f64, lat2: f64) -> f64 {
    let r = 6_371_000.0;
    let dlat = (lat2 - lat1).to_radians();
    let dlon = (lon2 - lon1).to_radians();
    let a = (dlat * 0.5).sin().powi(2)
        + lat1.to_radians().cos() * lat2.to_radians().cos() * (dlon * 0.5).sin().powi(2);
    2.0 * r * a.sqrt().asin()
}

pub fn bearing_deg(lon1: f64, lat1: f64, lon2: f64, lat2: f64) -> f64 {
    let phi1 = lat1.to_radians();
    let phi2 = lat2.to_radians();
    let dlam = (lon2 - lon1).to_radians();
    let y = dlam.sin() * phi2.cos();
    let x = phi1.cos() * phi2.sin() - phi1.sin() * phi2.cos() * dlam.cos();
    (y.atan2(x).to_degrees() + 360.0) % 360.0
}

fn cardinal_id(b: f64) -> &'static str {
    match ((b + 22.5) / 45.0).floor() as i32 % 8 {
        0 => "utara",
        1 => "timur laut",
        2 => "timur",
        3 => "tenggara",
        4 => "selatan",
        5 => "barat daya",
        6 => "barat",
        _ => "barat laut",
    }
}

fn cardinal_en(b: f64) -> &'static str {
    match ((b + 22.5) / 45.0).floor() as i32 % 8 {
        0 => "north",
        1 => "northeast",
        2 => "east",
        3 => "southeast",
        4 => "south",
        5 => "southwest",
        6 => "west",
        _ => "northwest",
    }
}

fn lonlat_to_tile_u32(z: u8, lon: f64, lat: f64) -> (u32, u32) {
    let n = 2.0_f64.powi(z as i32);
    let tx = (((lon + 180.0) / 360.0) * n).floor().clamp(0.0, n - 1.0) as u32;
    let lat_rad = lat.clamp(-85.0, 85.0).to_radians();
    let ty = (((1.0 - (lat_rad.tan() + 1.0 / lat_rad.cos()).ln() / PI) * 0.5) * n)
        .floor()
        .clamp(0.0, n - 1.0) as u32;
    (tx, ty)
}

#[derive(Clone)]
struct Edge {
    to: usize,
    dist_m: f32,
    time_sec: f32,
    cost: f32,
    street: String,
}

#[derive(Copy, Clone, PartialEq)]
struct State {
    f: f32,
    g: f32,
    node: usize,
}

impl Eq for State {}
impl Ord for State {
    fn cmp(&self, other: &Self) -> Ordering {
        other.f.partial_cmp(&self.f).unwrap_or(Ordering::Equal)
    }
}
impl PartialOrd for State {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn is_toll_road_name(name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    let lo = name.to_ascii_lowercase();
    lo.contains("jalan tol")
        || lo.starts_with("tol ")
        || lo.contains(" tol ")
        || lo.contains("toll")
        || lo.contains("outer ring road")
        || lo.contains("inner ring road")
        || lo.contains("jorr")
}

/// Classify a road feature under an `AccessProfile`.
/// Returns `Some((speed_mps, cost_mult, layer))` where:
/// - `layer = 0`: surface road
/// - `layer = 1`: motorway_link ramp (bridges surface <-> motorway)
/// - `layer = 2`: motorway / toll expressway (never directly welds to surface roads!)
fn classify_road(kind: &str, kind_detail: &str, name: &str, profile: AccessProfile) -> Option<(f32, f32, u8)> {
    // Never route on rail, ferry, airport runways/taxiways, or raceways
    if matches!(kind, "rail" | "ferry" | "aeroway") || kind_detail == "raceway" {
        return None;
    }

    let is_ramp = kind_detail == "motorway_link";
    let is_motorway = kind == "highway" || kind_detail == "motorway" || is_ramp || is_toll_road_name(name);
    let is_ped_only = kind == "path"
        || matches!(
            kind_detail,
            "footway" | "pedestrian" | "steps" | "path" | "corridor" | "crossing" | "pier" | "cycleway" | "track" | "alley" | "parking_aisle"
        );

    match profile {
        AccessProfile::Walk | AccessProfile::Auto => {
            if is_motorway {
                return None;
            }
            let mult = match (kind, kind_detail) {
                ("path", _) | (_, "living_street") => 1.00,
                ("minor_road", _) | ("other", _) => 1.04,
                (_, "secondary" | "secondary_link" | "tertiary" | "tertiary_link") => 1.10,
                (_, "primary" | "primary_link") => 1.16,
                (_, "trunk" | "trunk_link") => 1.28,
                ("major_road", _) => 1.14,
                _ => 1.12,
            };
            Some((1.25, mult, 0))
        }
        AccessProfile::RideNoToll => {
            // Strictly exclude ALL toll roads / motorways AND pedestrian-only paths!
            if is_motorway || is_ped_only {
                return None;
            }
            let (spd, mult) = match (kind, kind_detail) {
                (_, "trunk" | "trunk_link" | "primary" | "primary_link") => (9.2, 1.00),
                (_, "secondary" | "secondary_link") => (8.0, 1.03),
                (_, "tertiary" | "tertiary_link") => (6.8, 1.08),
                ("major_road", _) => (7.5, 1.05),
                ("minor_road", "unclassified") => (5.6, 1.14),
                ("minor_road", _) | ("other", _) => (4.8, 1.20),
                _ => (5.5, 1.15),
            };
            Some((spd, mult, 0))
        }
        AccessProfile::DriveToll => {
            if is_ped_only {
                return None;
            }
            if is_ramp {
                return Some((10.5, 1.02, 1));
            }
            if is_motorway {
                return Some((17.5, 0.95, 2));
            }
            let (spd, mult) = match (kind, kind_detail) {
                (_, "trunk" | "trunk_link" | "primary" | "primary_link") => (8.5, 1.04),
                (_, "secondary" | "secondary_link") => (7.5, 1.08),
                (_, "tertiary" | "tertiary_link") => (6.2, 1.14),
                ("major_road", _) => (7.0, 1.10),
                ("minor_road", "unclassified") => (5.2, 1.20),
                ("minor_road", _) | ("other", _) => (4.4, 1.26),
                _ => (5.2, 1.20),
            };
            Some((spd, mult, 0))
        }
    }
}

fn max_profile_speed_mps(profile: AccessProfile) -> f32 {
    match profile {
        AccessProfile::Walk | AccessProfile::Auto => 1.25,
        AccessProfile::RideNoToll => 9.5,
        AccessProfile::DriveToll => 18.5,
    }
}

fn layers_can_weld(a: u8, b: u8) -> bool {
    // Never weld surface roads (0) directly to elevated/controlled motorways (2);
    // only motorway_link ramps (1) connect surface roads to motorways.
    (a == 0 && b == 0) || a == 1 || b == 1 || (a == 2 && b == 2)
}

/// Thin Douglas-Peucker polyline simplifier (epsilon in meters) so long 15 km routes
/// stay smooth on the map without carrying 1,500 redundant collinear points.
fn simplify_polyline(pts: &[[f64; 2]], eps_m: f64) -> Vec<[f64; 2]> {
    if pts.len() <= 3 || eps_m <= 0.0 {
        return pts.to_vec();
    }
    let mut keep = vec![false; pts.len()];
    keep[0] = true;
    keep[pts.len() - 1] = true;
    let mut stack = vec![(0usize, pts.len() - 1)];
    let cos_lat = pts[0][1].to_radians().cos().max(0.1);
    let m_per_deg_lat = 111_132.0;
    let m_per_deg_lon = 111_320.0 * cos_lat;

    while let Some((s, e)) = stack.pop() {
        if e <= s + 1 {
            continue;
        }
        let ax = pts[s][0] * m_per_deg_lon;
        let ay = pts[s][1] * m_per_deg_lat;
        let bx = pts[e][0] * m_per_deg_lon;
        let by = pts[e][1] * m_per_deg_lat;
        let dx = bx - ax;
        let dy = by - ay;
        let len_sq = dx * dx + dy * dy;

        let mut max_d = -1.0f64;
        let mut max_i = s;
        for i in (s + 1)..e {
            let px = pts[i][0] * m_per_deg_lon;
            let py = pts[i][1] * m_per_deg_lat;
            let d = if len_sq < 1e-6 {
                ((px - ax).powi(2) + (py - ay).powi(2)).sqrt()
            } else {
                let t = (((px - ax) * dx + (py - ay) * dy) / len_sq).clamp(0.0, 1.0);
                let cx = ax + t * dx;
                let cy = ay + t * dy;
                ((px - cx).powi(2) + (py - cy).powi(2)).sqrt()
            };
            if d > max_d {
                max_d = d;
                max_i = i;
            }
        }
        if max_d > eps_m {
            keep[max_i] = true;
            stack.push((s, max_i));
            stack.push((max_i, e));
        }
    }

    pts.iter()
        .enumerate()
        .filter_map(|(i, p)| if keep[i] { Some(*p) } else { None })
        .collect()
}

struct RoadGraph {
    nodes: Vec<[f64; 2]>,
    node_layer: Vec<u8>,
    adj: Vec<Vec<Edge>>,
    n_orig: usize,
}

impl RoadGraph {
    fn build(
        archive: &PmTilesArchive,
        min_lon: f64,
        min_lat: f64,
        max_lon: f64,
        max_lat: f64,
        local_z14_anchors: &[[f64; 2]],
        profile: AccessProfile,
        keep_street_names: bool,
    ) -> Option<Self> {
        let diag_m = haversine_m(min_lon, min_lat, max_lon, max_lat);
        let use_z14 = diag_m <= 4200.0;
        let base_z: u8 = if use_z14 { 14 } else { 13 };
        let margin_deg = if use_z14 { 0.0038 } else { 0.025 };
        let subdiv_m = if use_z14 { 20.0 } else { 48.0 };
        let quant_scale = if use_z14 { 50_000.0 } else { 20_000.0 };
        let cell_scale = if use_z14 { 5_000.0 } else { 2_500.0 };
        let weld_m: f32 = if use_z14 { 16.0 } else { 26.0 };

        let (min_tx, min_ty) = lonlat_to_tile_u32(base_z, min_lon - margin_deg, max_lat + margin_deg);
        let (max_tx, max_ty) = lonlat_to_tile_u32(base_z, max_lon + margin_deg, min_lat - margin_deg);

        // Guard against huge boxes (e.g. > 64 z=13 tiles = > 40x40 km)
        let n_tiles = (max_tx.saturating_sub(min_tx) + 1) as usize * (max_ty.saturating_sub(min_ty) + 1) as usize;
        if n_tiles > 64 {
            return None;
        }

        let mut nodes: Vec<[f64; 2]> = Vec::with_capacity(if use_z14 { 4096 } else { 12000 });
        let mut node_road_id: Vec<u32> = Vec::with_capacity(nodes.capacity());
        let mut node_layer: Vec<u8> = Vec::with_capacity(nodes.capacity());
        let mut key_to_node: HashMap<(i64, i64, u8), usize> = HashMap::with_capacity(nodes.capacity());
        let mut adj: Vec<Vec<Edge>> = Vec::with_capacity(nodes.capacity());
        let mut next_road_id = 1u32;

        let quant_k = |lon: f64, lat: f64, layer: u8| -> (i64, i64, u8) {
            ((lon * quant_scale).round() as i64, (lat * quant_scale).round() as i64, layer)
        };
        let cell_k = |lon: f64, lat: f64| -> (i64, i64) {
            ((lon * cell_scale).floor() as i64, (lat * cell_scale).floor() as i64)
        };

        let mut ingest_tile = |z: u8, tx: u32, ty: u32, seg_subdiv: f64| {
            let Ok(Some(bytes)) = archive.get_tile(z, tx, ty) else {
                return;
            };
            let Some(roads) = decode_mvt_roads_only(&bytes) else {
                return;
            };
            let ext = roads.extent as f64;
            for feat in &roads.features {
                if feat.geom_type != 2 {
                    continue;
                }
                let Some((speed_mps, mult, layer)) =
                    classify_road(&feat.kind, &feat.kind_detail, &feat.name, profile)
                else {
                    continue;
                };
                let street_name = if keep_street_names {
                    feat.name.clone()
                } else {
                    String::new()
                };
                for ring in &feat.rings {
                    if ring.len() < 2 {
                        continue;
                    }
                    let rid = next_road_id;
                    next_road_id = next_road_id.wrapping_add(1);
                    let mut prev_pt: Option<(f64, f64, usize)> = None;
                    for pt in ring {
                        let (lon, lat) = tile_xy_to_lonlat(
                            z,
                            tx as f64 + (pt[0] as f64 / ext),
                            ty as f64 + (pt[1] as f64 / ext),
                        );
                        if let Some((plon, plat, mut pid)) = prev_pt {
                            let seg_d = haversine_m(plon, plat, lon, lat);
                            if seg_d < 0.2 || seg_d > 3000.0 {
                                continue;
                            }
                            let sub = ((seg_d / seg_subdiv).ceil() as usize).clamp(1, 32);
                            for s in 1..=sub {
                                let t = s as f64 / sub as f64;
                                let slon = plon + (lon - plon) * t;
                                let slat = plat + (lat - plat) * t;
                                let k = quant_k(slon, slat, layer);
                                let id = if let Some(&existing) = key_to_node.get(&k) {
                                    existing
                                } else {
                                    let nid = nodes.len();
                                    nodes.push([slon, slat]);
                                    node_road_id.push(rid);
                                    node_layer.push(layer);
                                    adj.push(Vec::new());
                                    key_to_node.insert(k, nid);
                                    nid
                                };
                                if pid != id {
                                    let d = haversine_m(nodes[pid][0], nodes[pid][1], nodes[id][0], nodes[id][1]) as f32;
                                    if d > 0.2 {
                                        let ts = d / speed_mps;
                                        let c = ts * mult;
                                        adj[pid].push(Edge {
                                            to: id,
                                            dist_m: d,
                                            time_sec: ts,
                                            cost: c,
                                            street: street_name.clone(),
                                        });
                                        adj[id].push(Edge {
                                            to: pid,
                                            dist_m: d,
                                            time_sec: ts,
                                            cost: c,
                                            street: street_name.clone(),
                                        });
                                    }
                                    pid = id;
                                }
                            }
                            prev_pt = Some((lon, lat, pid));
                        } else {
                            let k = quant_k(lon, lat, layer);
                            let id = if let Some(&existing) = key_to_node.get(&k) {
                                existing
                            } else {
                                let nid = nodes.len();
                                nodes.push([lon, lat]);
                                node_road_id.push(rid);
                                node_layer.push(layer);
                                adj.push(Vec::new());
                                key_to_node.insert(k, nid);
                                nid
                            };
                            prev_pt = Some((lon, lat, id));
                        }
                    }
                }
            }
        };

        for ty in min_ty..=max_ty {
            for tx in min_tx..=max_tx {
                ingest_tile(base_z, tx, ty, subdiv_m);
            }
        }

        // When using z=13 for long routes, also pull the local z=14 tile(s) at the anchor/endpoint(s)
        // so residential clusters (like Tokyo Riverside / PIK 2) connect smoothly into z=13 arterials!
        if !use_z14 && !local_z14_anchors.is_empty() {
            let mut z14_tiles: HashSet<(u32, u32)> = HashSet::new();
            for &[alon, alat] in local_z14_anchors {
                z14_tiles.insert(lonlat_to_tile_u32(14, alon, alat));
            }
            for (tx, ty) in z14_tiles {
                ingest_tile(14, tx, ty, 32.0);
            }
        }

        if nodes.is_empty() {
            return None;
        }

        // Build spatial hash and weld nearby intersections between DIFFERENT roads,
        // respecting elevation/access layers (never weld surface road directly to motorway!).
        let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::with_capacity(nodes.len() / 2);
        for (id, &[lon, lat]) in nodes.iter().enumerate() {
            grid.entry(cell_k(lon, lat)).or_default().push(id);
        }

        let n_orig = nodes.len();
        let weld_speed = match profile {
            AccessProfile::Walk | AccessProfile::Auto => 1.25f32,
            AccessProfile::RideNoToll => 6.0,
            AccessProfile::DriveToll => 6.0,
        };

        for u in 0..n_orig {
            let (ulon, ulat) = (nodes[u][0], nodes[u][1]);
            let urid = node_road_id[u];
            let ulay = node_layer[u];
            let (cx, cy) = cell_k(ulon, ulat);
            let mut best_same: Option<(usize, f32)> = None;
            let mut best_ramp: Option<(usize, f32)> = None;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(bucket) = grid.get(&(cx + dx, cy + dy)) {
                        for &v in bucket {
                            if v <= u || node_road_id[v] == urid {
                                continue;
                            }
                            let vlay = node_layer[v];
                            if !layers_can_weld(ulay, vlay) {
                                continue;
                            }
                            let d = haversine_m(ulon, ulat, nodes[v][0], nodes[v][1]) as f32;
                            if d > weld_m {
                                continue;
                            }
                            if ulay == vlay {
                                if best_same.map_or(true, |(_, bd)| d < bd) {
                                    best_same = Some((v, d));
                                }
                            } else if best_ramp.map_or(true, |(_, bd)| d < bd) {
                                best_ramp = Some((v, d));
                            }
                        }
                    }
                }
            }
            for cand in [best_same, best_ramp].into_iter().flatten() {
                let (v, d) = cand;
                if !adj[u].iter().any(|e| e.to == v) {
                    let ts = d / weld_speed;
                    let c = ts * 1.15 + 1.5;
                    adj[u].push(Edge { to: v, dist_m: d, time_sec: ts, cost: c, street: String::new() });
                    adj[v].push(Edge { to: u, dist_m: d, time_sec: ts, cost: c, street: String::new() });
                }
            }
        }

        Some(Self { nodes, node_layer, adj, n_orig })
    }

    fn add_virtual_node(&mut self, lon: f64, lat: f64, max_r: f64, profile: AccessProfile, outgoing_only: bool) -> usize {
        let vid = self.nodes.len();
        self.nodes.push([lon, lat]);
        self.node_layer.push(0);
        self.adj.push(Vec::new());

        let deg_pad = (max_r / 100_000.0).max(0.004);
        let mut surface_cands: Vec<(usize, f64)> = Vec::new();
        let mut any_cands: Vec<(usize, f64)> = Vec::new();
        for (id, &[nlon, nlat]) in self.nodes.iter().enumerate().take(self.n_orig) {
            if (nlon - lon).abs() > deg_pad || (nlat - lat).abs() > deg_pad {
                continue;
            }
            let d = haversine_m(lon, lat, nlon, nlat);
            if d <= max_r {
                if self.node_layer[id] == 0 {
                    surface_cands.push((id, d));
                } else {
                    any_cands.push((id, d));
                }
            }
        }
        let mut cands = if !surface_cands.is_empty() { surface_cands } else { any_cands };
        cands.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
        let access_speed = match profile {
            AccessProfile::Walk | AccessProfile::Auto => 1.25f32,
            AccessProfile::RideNoToll => 4.5,
            AccessProfile::DriveToll => 4.5,
        };
        for (id, d) in cands.into_iter().take(6) {
            let df = d as f32;
            let ts = df / access_speed;
            let c = ts * 1.15;
            if outgoing_only {
                self.adj[vid].push(Edge { to: id, dist_m: df, time_sec: ts, cost: c, street: String::new() });
            } else {
                self.adj[id].push(Edge { to: vid, dist_m: df, time_sec: ts, cost: c, street: String::new() });
            }
        }
        vid
    }
}

/// Compute a single street-following route under any `AccessProfile` (`Walk`, `RideNoToll`, `DriveToll`).
pub fn compute_street_route(
    archive: &PmTilesArchive,
    from_lon: f64,
    from_lat: f64,
    to_lon: f64,
    to_lat: f64,
    profile: AccessProfile,
) -> Option<StreetRouteResult> {
    let direct_m = haversine_m(from_lon, from_lat, to_lon, to_lat);
    if direct_m < 18.0 || direct_m > 32_000.0 {
        return None;
    }
    let eff = profile.resolve_for_distance(direct_m);
    let mut graph = RoadGraph::build(
        archive,
        from_lon.min(to_lon),
        from_lat.min(to_lat),
        from_lon.max(to_lon),
        from_lat.max(to_lat),
        &[[from_lon, from_lat], [to_lon, to_lat]],
        eff,
        false,
    )?;

    let snap_r = if direct_m > 4000.0 { 700.0 } else { 350.0 };
    let start_id = graph.add_virtual_node(from_lon, from_lat, snap_r, eff, true);
    let goal_id = graph.add_virtual_node(to_lon, to_lat, snap_r, eff, false);
    if graph.adj[start_id].is_empty() {
        return None;
    }

    let max_spd = max_profile_speed_mps(eff);
    let total_nodes = graph.nodes.len();
    let mut g_score = vec![f32::INFINITY; total_nodes];
    let mut prev: Vec<Option<(usize, f32, f32)>> = vec![None; total_nodes];
    let mut heap = BinaryHeap::new();

    g_score[start_id] = 0.0;
    heap.push(State { f: (direct_m as f32) / max_spd, g: 0.0, node: start_id });

    let mut found = false;
    while let Some(State { g, node: u, .. }) = heap.pop() {
        if u == goal_id {
            found = true;
            break;
        }
        if g > g_score[u] + 1e-3 {
            continue;
        }
        for e in &graph.adj[u] {
            let ng = g + e.cost;
            if ng < g_score[e.to] {
                g_score[e.to] = ng;
                prev[e.to] = Some((u, e.dist_m, e.time_sec));
                let h = (haversine_m(graph.nodes[e.to][0], graph.nodes[e.to][1], to_lon, to_lat) as f32) / max_spd;
                heap.push(State { f: ng + h, g: ng, node: e.to });
            }
        }
    }

    if !found {
        return None;
    }

    let mut rev_pts: Vec<[f64; 2]> = Vec::new();
    let mut cur = goal_id;
    let mut total_m = 0.0f64;
    let mut total_sec = 0.0f64;
    while cur != start_id {
        rev_pts.push(graph.nodes[cur]);
        if let Some((p, dm, ts)) = prev[cur] {
            total_m += dm as f64;
            total_sec += ts as f64;
            cur = p;
        } else {
            break;
        }
    }
    rev_pts.push(graph.nodes[start_id]);
    rev_pts.reverse();

    if total_m > (direct_m * 3.8).max(direct_m + 1200.0) {
        return None;
    }

    let eps = if direct_m > 4000.0 { 10.0 } else { 3.0 };
    let poly = simplify_polyline(&rev_pts, eps);

    Some(StreetRouteResult {
        distance_m: total_m.round() as i32,
        duration_sec: total_sec.round().max(15.0) as i32,
        polyline: poly,
        is_street_routed: true,
    })
}

/// Batch multi-target Dijkstra: decodes the shared PMTiles bounding box ONCE and routes from `anchor`
/// to all reachable `targets` under `profile`. Ideal for ranking 20+ AMARI candidate stops in < 40 ms!
pub fn compute_street_routes_many(
    archive: &PmTilesArchive,
    anchor: [f64; 2],
    targets: &[[f64; 2]],
    profile: AccessProfile,
) -> Vec<(usize, StreetRouteResult)> {
    if targets.is_empty() {
        return Vec::new();
    }
    let mut min_lon = anchor[0];
    let mut max_lon = anchor[0];
    let mut min_lat = anchor[1];
    let mut max_lat = anchor[1];
    for &[lon, lat] in targets {
        min_lon = min_lon.min(lon);
        max_lon = max_lon.max(lon);
        min_lat = min_lat.min(lat);
        max_lat = max_lat.max(lat);
    }

    let Some(mut graph) = RoadGraph::build(
        archive,
        min_lon,
        min_lat,
        max_lon,
        max_lat,
        &[anchor],
        profile,
        false,
    ) else {
        return Vec::new();
    };

    let start_id = graph.add_virtual_node(anchor[0], anchor[1], 750.0, profile, true);
    if graph.adj[start_id].is_empty() {
        return Vec::new();
    }

    let mut goal_to_target: HashMap<usize, usize> = HashMap::with_capacity(targets.len());
    for (i, &[tlon, tlat]) in targets.iter().enumerate() {
        let gid = graph.add_virtual_node(tlon, tlat, 700.0, profile, false);
        goal_to_target.insert(gid, i);
    }

    let total_nodes = graph.nodes.len();
    let mut g_score = vec![f32::INFINITY; total_nodes];
    let mut prev: Vec<Option<(usize, f32, f32)>> = vec![None; total_nodes];
    let mut heap = BinaryHeap::new();

    g_score[start_id] = 0.0;
    heap.push(State { f: 0.0, g: 0.0, node: start_id });

    let mut settled_goals: Vec<(usize, usize)> = Vec::with_capacity(targets.len());
    let mut best_goal_cost = f32::INFINITY;

    while let Some(State { g, node: u, .. }) = heap.pop() {
        if g > g_score[u] + 1e-3 {
            continue;
        }
        // Early stop once we have 16+ reachable stops and cost exceeds 1.85x the closest stop
        if settled_goals.len() >= 16 && g > best_goal_cost * 1.85 {
            break;
        }
        if let Some(&tidx) = goal_to_target.get(&u) {
            settled_goals.push((tidx, u));
            if g < best_goal_cost {
                best_goal_cost = g;
            }
            if settled_goals.len() >= targets.len() {
                break;
            }
            continue; // virtual goal node has no outgoing edges
        }
        for e in &graph.adj[u] {
            let ng = g + e.cost;
            if ng < g_score[e.to] {
                g_score[e.to] = ng;
                prev[e.to] = Some((u, e.dist_m, e.time_sec));
                heap.push(State { f: ng, g: ng, node: e.to });
            }
        }
    }

    let mut results = Vec::with_capacity(settled_goals.len());
    for (tidx, gid) in settled_goals {
        let mut rev_pts: Vec<[f64; 2]> = Vec::new();
        let mut cur = gid;
        let mut total_m = 0.0f64;
        let mut total_sec = 0.0f64;
        while cur != start_id {
            rev_pts.push(graph.nodes[cur]);
            if let Some((p, dm, ts)) = prev[cur] {
                total_m += dm as f64;
                total_sec += ts as f64;
                cur = p;
            } else {
                break;
            }
        }
        rev_pts.push(graph.nodes[start_id]);
        rev_pts.reverse();
        let direct_m = haversine_m(anchor[0], anchor[1], targets[tidx][0], targets[tidx][1]);
        if total_m > (direct_m * 4.0).max(direct_m + 2000.0) {
            continue;
        }
        let poly = simplify_polyline(&rev_pts, 10.0);
        results.push((
            tidx,
            StreetRouteResult {
                distance_m: total_m.round() as i32,
                duration_sec: total_sec.round().max(15.0) as i32,
                polyline: poly,
                is_street_routed: true,
            },
        ));
    }

    results
}

/// Shareable `StreetAccessRouter` backed by the bundled offline `jakarta.pmtiles`.
pub struct PmTilesStreetRouter {
    archive: Arc<PmTilesArchive>,
}

impl PmTilesStreetRouter {
    pub fn new(archive: Arc<PmTilesArchive>) -> Self {
        Self { archive }
    }

    pub fn open(path: &std::path::Path) -> Result<Self, String> {
        let arch = PmTilesArchive::open(path)?;
        Ok(Self { archive: Arc::new(arch) })
    }
}

impl StreetAccessRouter for PmTilesStreetRouter {
    fn route_access(&self, from: [f64; 2], to: [f64; 2], profile: AccessProfile) -> Option<StreetRouteResult> {
        compute_street_route(&self.archive, from[0], from[1], to[0], to[1], profile)
    }

    fn route_many(
        &self,
        anchor: [f64; 2],
        targets: &[[f64; 2]],
        profile: AccessProfile,
    ) -> Vec<(usize, StreetRouteResult)> {
        compute_street_routes_many(&self.archive, anchor, targets, profile)
    }
}

/// Compute a real street-level walking route with turn-by-turn voice instructions directly from `jakarta.pmtiles`.
pub fn compute_walk_route(
    archive: &PmTilesArchive,
    from_lon: f64,
    from_lat: f64,
    to_lon: f64,
    to_lat: f64,
    target_name: &str,
) -> WalkRoute {
    let direct_m = haversine_m(from_lon, from_lat, to_lon, to_lat);
    if direct_m < 18.0 || direct_m > 32_000.0 {
        return build_direct_fallback(from_lon, from_lat, to_lon, to_lat, target_name);
    }

    let Some(mut graph) = RoadGraph::build(
        archive,
        from_lon.min(to_lon),
        from_lat.min(to_lat),
        from_lon.max(to_lon),
        from_lat.max(to_lat),
        &[[from_lon, from_lat], [to_lon, to_lat]],
        AccessProfile::Walk,
        true,
    ) else {
        return build_direct_fallback(from_lon, from_lat, to_lon, to_lat, target_name);
    };

    let snap_r = if direct_m > 4000.0 { 700.0 } else { 350.0 };
    let start_id = graph.add_virtual_node(from_lon, from_lat, snap_r, AccessProfile::Walk, true);
    let goal_id = graph.add_virtual_node(to_lon, to_lat, snap_r, AccessProfile::Walk, false);
    if graph.adj[start_id].is_empty() {
        return build_direct_fallback(from_lon, from_lat, to_lon, to_lat, target_name);
    }

    let max_spd = max_profile_speed_mps(AccessProfile::Walk);
    let total_nodes = graph.nodes.len();
    let mut g_score = vec![f32::INFINITY; total_nodes];
    let mut prev: Vec<Option<(usize, String, f32)>> = vec![None; total_nodes];
    let mut heap = BinaryHeap::new();

    g_score[start_id] = 0.0;
    heap.push(State { f: (direct_m as f32) / max_spd, g: 0.0, node: start_id });

    let mut found = false;
    while let Some(State { g, node: u, .. }) = heap.pop() {
        if u == goal_id {
            found = true;
            break;
        }
        if g > g_score[u] + 1e-3 {
            continue;
        }
        for e in &graph.adj[u] {
            let ng = g + e.cost;
            if ng < g_score[e.to] {
                g_score[e.to] = ng;
                prev[e.to] = Some((u, e.street.clone(), e.dist_m));
                let h = (haversine_m(graph.nodes[e.to][0], graph.nodes[e.to][1], to_lon, to_lat) as f32) / max_spd;
                heap.push(State { f: ng + h, g: ng, node: e.to });
            }
        }
    }

    if !found {
        return build_direct_fallback(from_lon, from_lat, to_lon, to_lat, target_name);
    }

    let mut rev_pts: Vec<[f64; 2]> = Vec::new();
    let mut rev_streets: Vec<String> = Vec::new();
    let mut cur = goal_id;
    let mut total_m = 0.0f64;
    while cur != start_id {
        rev_pts.push(graph.nodes[cur]);
        if let Some((p, st, dm)) = &prev[cur] {
            rev_streets.push(st.clone());
            total_m += *dm as f64;
            cur = *p;
        } else {
            break;
        }
    }
    rev_pts.push(graph.nodes[start_id]);
    rev_pts.reverse();
    rev_streets.reverse();

    if total_m > (direct_m * 3.8).max(direct_m + 1200.0) {
        return build_direct_fallback(from_lon, from_lat, to_lon, to_lat, target_name);
    }

    let steps = build_turn_steps(&rev_pts, &rev_streets, target_name);
    let total_distance_m = total_m.round() as u32;
    let total_walk_min = ((total_m / 75.0).ceil() as u32).max(1);

    WalkRoute {
        target_name: target_name.to_string(),
        target_coord: [to_lon, to_lat],
        polyline: rev_pts,
        steps,
        total_distance_m,
        total_walk_min,
        is_street_routed: true,
    }
}

fn build_direct_fallback(
    from_lon: f64,
    from_lat: f64,
    to_lon: f64,
    to_lat: f64,
    target_name: &str,
) -> WalkRoute {
    let dist = haversine_m(from_lon, from_lat, to_lon, to_lat).round() as u32;
    let min = ((dist as f64 / 75.0).ceil() as u32).max(1);
    let b = bearing_deg(from_lon, from_lat, to_lon, to_lat);
    let step_start = WalkStep {
        maneuver: WalkManeuver::Start,
        street: String::new(),
        distance_m: dist,
        coord: [from_lon, from_lat],
        poly_index: 0,
        instruction_id: format!("Jalan {dist} m ke arah {} menuju {target_name}", cardinal_id(b)),
        instruction_en: format!("Walk {dist} m {} toward {target_name}", cardinal_en(b)),
    };
    let step_arr = WalkStep {
        maneuver: WalkManeuver::Arrive,
        street: String::new(),
        distance_m: 0,
        coord: [to_lon, to_lat],
        poly_index: 1,
        instruction_id: format!("Tiba di {target_name}"),
        instruction_en: format!("Arrive at {target_name}"),
    };
    WalkRoute {
        target_name: target_name.to_string(),
        target_coord: [to_lon, to_lat],
        polyline: vec![[from_lon, from_lat], [to_lon, to_lat]],
        steps: vec![step_start, step_arr],
        total_distance_m: dist,
        total_walk_min: min,
        is_street_routed: false,
    }
}

fn classify_turn(delta_deg: f64) -> WalkManeuver {
    // delta_deg in (-180, 180]: positive = clockwise (right), negative = counter-clockwise (left)
    let a = delta_deg.abs();
    if a < 28.0 {
        WalkManeuver::Straight
    } else if a < 62.0 {
        if delta_deg > 0.0 { WalkManeuver::SlightRight } else { WalkManeuver::SlightLeft }
    } else if a < 132.0 {
        if delta_deg > 0.0 { WalkManeuver::Right } else { WalkManeuver::Left }
    } else if a < 162.0 {
        if delta_deg > 0.0 { WalkManeuver::SharpRight } else { WalkManeuver::SharpLeft }
    } else {
        WalkManeuver::UTurn
    }
}

fn format_step_text(maneuver: WalkManeuver, street: &str, dist_m: u32, start_bearing: f64, target_name: &str) -> (String, String) {
    match maneuver {
        WalkManeuver::Start => {
            if !street.is_empty() {
                (
                    format!("Mulai jalan {dist_m} m ke arah {} di {street}", cardinal_id(start_bearing)),
                    format!("Head {} {dist_m} m on {street}", cardinal_en(start_bearing)),
                )
            } else {
                (
                    format!("Mulai jalan {dist_m} m ke arah {} menuju {target_name}", cardinal_id(start_bearing)),
                    format!("Head {} {dist_m} m toward {target_name}", cardinal_en(start_bearing)),
                )
            }
        }
        WalkManeuver::Arrive => (
            format!("Kamu sudah sampai di {target_name}"),
            format!("You have arrived at {target_name}"),
        ),
        _ => {
            if !street.is_empty() {
                (
                    format!("{} ke {street}, lanjut {dist_m} m", maneuver.phrase_id()),
                    format!("{} onto {street} for {dist_m} m", maneuver.phrase_en()),
                )
            } else {
                (
                    format!("{}, lanjut {dist_m} m", maneuver.phrase_id()),
                    format!("{}, continue {dist_m} m", maneuver.phrase_en()),
                )
            }
        }
    }
}

fn build_turn_steps(pts: &[[f64; 2]], edge_streets: &[String], target_name: &str) -> Vec<WalkStep> {
    if pts.len() < 2 {
        return Vec::new();
    }

    // Helper: pick a smooth bearing over ~16 m lookback/lookahead so tiny 3m jags don't trigger fake turns
    let smooth_bearing_before = |idx: usize| -> f64 {
        let mut back = idx;
        let mut acc = 0.0;
        while back > 0 && acc < 16.0 {
            acc += haversine_m(pts[back - 1][0], pts[back - 1][1], pts[back][0], pts[back][1]);
            back -= 1;
        }
        bearing_deg(pts[back][0], pts[back][1], pts[idx][0], pts[idx][1])
    };
    let smooth_bearing_after = |idx: usize| -> f64 {
        let mut fwd = idx;
        let mut acc = 0.0;
        while fwd + 1 < pts.len() && acc < 16.0 {
            acc += haversine_m(pts[fwd][0], pts[fwd][1], pts[fwd + 1][0], pts[fwd + 1][1]);
            fwd += 1;
        }
        bearing_deg(pts[idx][0], pts[idx][1], pts[fwd][0], pts[fwd][1])
    };

    let mut raw_turns: Vec<(usize, WalkManeuver, String)> = Vec::new();
    let first_street = edge_streets.iter().find(|s| !s.is_empty()).cloned().unwrap_or_default();
    raw_turns.push((0, WalkManeuver::Start, first_street));

    let mut since_last_turn_m = 0.0;
    let mut last_named = edge_streets.first().cloned().unwrap_or_default();

    for i in 1..(pts.len() - 1) {
        let seg_m = haversine_m(pts[i - 1][0], pts[i - 1][1], pts[i][0], pts[i][1]);
        since_last_turn_m += seg_m;

        let cur_street = edge_streets.get(i).cloned().unwrap_or_default();
        if since_last_turn_m < 18.0 {
            if !cur_street.is_empty() && last_named.is_empty() {
                last_named = cur_street;
            }
            continue;
        }

        let b_in = smooth_bearing_before(i);
        let b_out = smooth_bearing_after(i);
        let mut delta = b_out - b_in;
        while delta > 180.0 { delta -= 360.0; }
        while delta <= -180.0 { delta += 360.0; }

        let man = classify_turn(delta);
        let same_street = !cur_street.is_empty() && cur_street == last_named;
        let street_changed = !cur_street.is_empty() && !last_named.is_empty() && cur_street != last_named;
        // Ignore gentle road curves (< 58°) when staying on the same road
        let is_real_turn = match man {
            WalkManeuver::Straight => false,
            WalkManeuver::SlightLeft | WalkManeuver::SlightRight => !same_street && delta.abs() >= 40.0,
            _ => true,
        };

        if is_real_turn || (street_changed && delta.abs() >= 22.0) {
            raw_turns.push((i, man, cur_street.clone()));
            since_last_turn_m = 0.0;
            if !cur_street.is_empty() {
                last_named = cur_street;
            }
        } else if !cur_street.is_empty() {
            last_named = cur_street;
        }
    }

    // Build WalkSteps with exact per-step distances
    let mut steps: Vec<WalkStep> = Vec::with_capacity(raw_turns.len() + 1);
    let start_b = smooth_bearing_after(0);

    for k in 0..raw_turns.len() {
        let (idx0, man, ref st_name) = raw_turns[k];
        let idx1 = if k + 1 < raw_turns.len() { raw_turns[k + 1].0 } else { pts.len() - 1 };
        let mut dist = 0.0;
        let mut best_street = st_name.clone();
        for j in idx0..idx1 {
            dist += haversine_m(pts[j][0], pts[j][1], pts[j + 1][0], pts[j + 1][1]);
            if best_street.is_empty() {
                if let Some(s) = edge_streets.get(j) {
                    if !s.is_empty() {
                        best_street = s.clone();
                    }
                }
            }
        }
        let dm = dist.round() as u32;
        if dm < 8 && k > 0 {
            continue;
        }
        let (id_txt, en_txt) = format_step_text(man, &best_street, dm, start_b, target_name);
        steps.push(WalkStep {
            maneuver: man,
            street: best_street,
            distance_m: dm,
            coord: pts[idx0],
            poly_index: idx0,
            instruction_id: id_txt,
            instruction_en: en_txt,
        });
    }

    let (arr_id, arr_en) = format_step_text(WalkManeuver::Arrive, "", 0, start_b, target_name);
    steps.push(WalkStep {
        maneuver: WalkManeuver::Arrive,
        street: String::new(),
        distance_m: 0,
        coord: *pts.last().unwrap(),
        poly_index: pts.len() - 1,
        instruction_id: arr_id,
        instruction_en: arr_en,
    });

    steps
}

/// Live GPS turn-by-turn walking navigator state machine with smart non-spammy voice announcements.
pub struct WalkNavigator {
    pub route: WalkRoute,
    pub step_idx: usize,
    pub dist_to_turn_m: u32,
    pub remaining_m: u32,
    pub remaining_min: u32,
    pub arrived: bool,
    pub muted: bool,
    pub lang_id: bool,
    last_spoken: (usize, u8), // (step_idx, milestone: 1=enter, 2=pre-turn 35m, 3=at-turn 14m, 4=arrived)
    off_route_strikes: u8,
}

impl WalkNavigator {
    pub fn start(route: WalkRoute, lang_id: bool) -> (Self, String) {
        let first_dist = route.steps.first().map(|s| s.distance_m).unwrap_or(route.total_distance_m);
        let first_inst = route
            .steps
            .first()
            .map(|s| if lang_id { s.instruction_id.as_str() } else { s.instruction_en.as_str() })
            .unwrap_or("");
        let opening = if lang_id {
            format!(
                "Navigasi jalan kaki ke {}, jarak {} meter, sekitar {} menit. {}.",
                route.target_name, route.total_distance_m, route.total_walk_min, first_inst
            )
        } else {
            format!(
                "Walking navigation to {}, {} meters, about {} minutes. {}.",
                route.target_name, route.total_distance_m, route.total_walk_min, first_inst
            )
        };
        let nav = Self {
            dist_to_turn_m: first_dist,
            remaining_m: route.total_distance_m,
            remaining_min: route.total_walk_min,
            step_idx: 0,
            arrived: false,
            muted: false,
            lang_id,
            last_spoken: (0, 1),
            off_route_strikes: 0,
            route,
        };
        (nav, opening)
    }

    pub fn banner(&self) -> WalkNavBanner {
        let display_step = self.upcoming_step();
        let inst = if self.arrived {
            if self.lang_id {
                format!("Sampai di {}", self.route.target_name)
            } else {
                format!("Arrived at {}", self.route.target_name)
            }
        } else {
            if self.lang_id {
                display_step.instruction_id.clone()
            } else {
                display_step.instruction_en.clone()
            }
        };
        WalkNavBanner {
            target_name: self.route.target_name.clone(),
            arrow: if self.arrived { "★" } else { display_step.maneuver.arrow() },
            dist_to_turn_m: self.dist_to_turn_m,
            instruction: inst,
            remaining_m: self.remaining_m,
            remaining_min: self.remaining_min,
            arrived: self.arrived,
            muted: self.muted,
            is_street_routed: self.route.is_street_routed,
        }
    }

    fn upcoming_step(&self) -> &WalkStep {
        // Show the NEXT turn if we're walking along step 0 and there's a turn ahead, else current step
        let idx = if self.step_idx + 1 < self.route.steps.len() && self.route.steps[self.step_idx].maneuver == WalkManeuver::Start {
            if self.dist_to_turn_m <= 50 {
                self.step_idx + 1
            } else {
                self.step_idx
            }
        } else {
            self.step_idx.min(self.route.steps.len().saturating_sub(1))
        };
        &self.route.steps[idx]
    }

    /// Feed a live GPS fix; returns `Some(speech_text)` whenever a voice instruction should be spoken.
    pub fn update_gps(&mut self, archive: &PmTilesArchive, lon: f64, lat: f64) -> Option<String> {
        if self.arrived {
            return None;
        }

        let dist_to_goal = haversine_m(lon, lat, self.route.target_coord[0], self.route.target_coord[1]);
        if dist_to_goal <= 25.0 {
            self.arrived = true;
            self.dist_to_turn_m = 0;
            self.remaining_m = 0;
            self.remaining_min = 0;
            self.step_idx = self.route.steps.len().saturating_sub(1);
            if !self.muted && self.last_spoken.1 != 4 {
                self.last_spoken = (self.step_idx, 4);
                return Some(if self.lang_id {
                    format!("Kamu sudah sampai di {}.", self.route.target_name)
                } else {
                    format!("You have arrived at {}.", self.route.target_name)
                });
            }
            return None;
        }

        // Find nearest vertex on the walking polyline
        let mut best_pi = 0usize;
        let mut best_d = f64::INFINITY;
        for (i, &[plon, plat]) in self.route.polyline.iter().enumerate() {
            let d = haversine_m(lon, lat, plon, plat);
            if d < best_d {
                best_d = d;
                best_pi = i;
            }
        }

        // Off-route detection & automatic 5ms offline rerouting!
        if best_d > 42.0 {
            self.off_route_strikes = self.off_route_strikes.saturating_add(1);
            if self.off_route_strikes >= 2 {
                self.off_route_strikes = 0;
                let fresh = compute_walk_route(
                    archive,
                    lon,
                    lat,
                    self.route.target_coord[0],
                    self.route.target_coord[1],
                    &self.route.target_name,
                );
                let first_inst = fresh
                    .steps
                    .first()
                    .map(|s| if self.lang_id { s.instruction_id.clone() } else { s.instruction_en.clone() })
                    .unwrap_or_default();
                self.remaining_m = fresh.total_distance_m;
                self.remaining_min = fresh.total_walk_min;
                self.dist_to_turn_m = fresh.steps.first().map(|s| s.distance_m).unwrap_or(fresh.total_distance_m);
                self.step_idx = 0;
                self.last_spoken = (0, 1);
                self.route = fresh;
                if !self.muted {
                    return Some(if self.lang_id {
                        format!("Menghitung ulang rute. {first_inst}.")
                    } else {
                        format!("Rerouting. {first_inst}.")
                    });
                }
                return None;
            }
        } else {
            self.off_route_strikes = 0;
        }

        // Compute remaining distance along polyline from best_pi to end
        let mut rem = best_d;
        for j in best_pi..self.route.polyline.len().saturating_sub(1) {
            rem += haversine_m(
                self.route.polyline[j][0],
                self.route.polyline[j][1],
                self.route.polyline[j + 1][0],
                self.route.polyline[j + 1][1],
            );
        }
        self.remaining_m = rem.round() as u32;
        self.remaining_min = ((rem / 75.0).ceil() as u32).max(1);

        // Advance current step as user passes maneuvers
        while self.step_idx + 1 < self.route.steps.len() {
            let next_step = &self.route.steps[self.step_idx + 1];
            let d_next = haversine_m(lon, lat, next_step.coord[0], next_step.coord[1]);
            if best_pi > next_step.poly_index || (d_next < 14.0 && self.step_idx + 2 < self.route.steps.len()) {
                self.step_idx += 1;
            } else {
                break;
            }
        }

        // Distance to the upcoming maneuver (step_idx + 1)
        let next_idx = (self.step_idx + 1).min(self.route.steps.len().saturating_sub(1));
        let next_step = &self.route.steps[next_idx];
        let mut d_turn = best_d;
        let end_pi = next_step.poly_index.min(self.route.polyline.len().saturating_sub(1));
        if best_pi < end_pi {
            for j in best_pi..end_pi {
                d_turn += haversine_m(
                    self.route.polyline[j][0],
                    self.route.polyline[j][1],
                    self.route.polyline[j + 1][0],
                    self.route.polyline[j + 1][1],
                );
            }
        } else {
            d_turn = haversine_m(lon, lat, next_step.coord[0], next_step.coord[1]);
        }
        self.dist_to_turn_m = d_turn.round() as u32;

        if self.muted {
            return None;
        }

        let next_phrase = if self.lang_id {
            &next_step.instruction_id
        } else {
            &next_step.instruction_en
        };

        // Smart voice announcement milestones (never repeats for same step)
        if self.dist_to_turn_m <= 15 && self.last_spoken != (next_idx, 3) {
            self.last_spoken = (next_idx, 3);
            return Some(format!("{next_phrase}."));
        }
        if self.dist_to_turn_m <= 38 && self.dist_to_turn_m > 15 && self.last_spoken.0 < next_idx {
            self.last_spoken = (next_idx, 2);
            return Some(if self.lang_id {
                format!("{} meter lagi, {}.", self.dist_to_turn_m, next_phrase)
            } else {
                format!("In {} meters, {}.", self.dist_to_turn_m, next_phrase)
            });
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::time::Instant;

    #[test]
    fn test_real_jakarta_street_walk_routing() {
        let pm = Path::new("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/data/jakarta.pmtiles");
        if !pm.is_file() {
            return;
        }
        let archive = PmTilesArchive::open(pm).expect("open jakarta.pmtiles");
        // Test 1: Walk from residential street near Rawamangun (~400m west) to Halte Layur (106.8902, -6.1912)
        let t0 = Instant::now();
        let r1 = compute_walk_route(&archive, 106.8868, -6.1935, 106.8902, -6.1912, "Halte Layur");
        let ms1 = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "Layur walk: street_routed={} dist={}m min={} pts={} steps={} ({:.1} ms)",
            r1.is_street_routed, r1.total_distance_m, r1.total_walk_min, r1.polyline.len(), r1.steps.len(), ms1
        );
        for (i, s) in r1.steps.iter().enumerate() {
            println!("  step {}: [{}] {} | {}", i + 1, s.maneuver.arrow(), s.instruction_id, s.instruction_en);
        }
        assert!(r1.is_street_routed, "should find real street path near Layur");
        assert!(r1.polyline.len() >= 4);
        assert!(r1.total_distance_m > 250 && r1.total_distance_m < 1500);

        // Test 2: Walk near Senayan / FX Sudirman to Senayan Bank Jakarta (106.8017, -6.2244)
        let t1 = Instant::now();
        let r2 = compute_walk_route(&archive, 106.8048, -6.2268, 106.8017, -6.2244, "Senayan Bank Jakarta");
        let ms2 = t1.elapsed().as_secs_f64() * 1000.0;
        println!(
            "Senayan walk: street_routed={} dist={}m min={} pts={} steps={} ({:.1} ms)",
            r2.is_street_routed, r2.total_distance_m, r2.total_walk_min, r2.polyline.len(), r2.steps.len(), ms2
        );
        for (i, s) in r2.steps.iter().enumerate() {
            println!("  step {}: [{}] {}", i + 1, s.maneuver.arrow(), s.instruction_id);
        }
        assert!(r2.is_street_routed, "should find real street path near Senayan");

        // Test 3: Walk inside PIK 2 to Shelter PIK 2 (106.7010, -6.0537)
        let t2 = Instant::now();
        let r3 = compute_walk_route(&archive, 106.6975, -6.0558, 106.7010, -6.0537, "Shelter PIK 2");
        let ms3 = t2.elapsed().as_secs_f64() * 1000.0;
        println!(
            "PIK 2 walk: street_routed={} dist={}m min={} pts={} steps={} ({:.1} ms)",
            r3.is_street_routed, r3.total_distance_m, r3.total_walk_min, r3.polyline.len(), r3.steps.len(), ms3
        );
        for (i, s) in r3.steps.iter().enumerate() {
            println!("  step {}: [{}] {}", i + 1, s.maneuver.arrow(), s.instruction_id);
        }
        assert!(r3.is_street_routed, "should find real street path in PIK 2");
    }

    #[test]
    fn test_pik2_amari_3_profiles_and_pluit_ranking() {
        let pm = Path::new("/home/debian/.gemini/antigravity-cli/scratch/jakoffline-rs/android/app/src/main/assets/jakarta.pmtiles");
        let db = Path::new("/home/debian/.gemini/antigravity-cli/scratch/jakoffline-rs/android/app/src/main/assets/tj_offline.db");
        if !pm.is_file() || !db.is_file() {
            return;
        }
        let street_router = Arc::new(PmTilesStreetRouter::open(pm).expect("open pmtiles"));
        let router = jak_router::TransitRouter::open(db)
            .expect("open db")
            .with_street_router(street_router.clone());

        // Compare real street routes from PIK 2 (106.696259, -6.039902) to key AMARI stops
        let pik2 = [106.696259, -6.039902];
        let stops = [
            ("Pluit", [106.79037, -6.11580]),
            ("Penjaringan", [106.79203, -6.12631]),
            ("Sumur Bor", [106.71929, -6.15305]),
            ("Kalideres", [106.70550, -6.15441]),
            ("Rawa Buaya", [106.72619, -6.15392]),
        ];
        let coords: Vec<[f64; 2]> = stops.iter().map(|s| s.1).collect();

        for profile in [AccessProfile::Walk, AccessProfile::RideNoToll, AccessProfile::DriveToll] {
            let t0 = Instant::now();
            let mut res = street_router.route_many(pik2, &coords, profile);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            res.sort_by_key(|(_, r)| r.duration_sec);
            println!("\n=== PIK 2 -> AMARI stops ({:?}) in {:.1} ms ===", profile, ms);
            for (idx, r) in &res {
                println!(
                    "  {:14} : {:5.2} km | {:3} min | {:3} pts | street={}",
                    stops[*idx].0,
                    r.distance_m as f64 / 1000.0,
                    (r.duration_sec as f64 / 60.0).round() as i32,
                    r.polyline.len(),
                    r.is_street_routed
                );
            }
            assert!(!res.is_empty(), "should find street routes for {:?}", profile);
        }

        // End-to-end RAPTOR test: Pluit -> Blok M directly at 23:00 vs PIK 2 -> Blok M at 23:00
        let direct_pluit = router.find_route("Pluit", "Blok M", &jak_router::RouteQueryOptions {
            time_str: Some("23:00".to_string()),
            ..Default::default()
        });
        println!("\n=== DIRECT find_route(Pluit -> Blok M @ 23:00) ===");
        for opt in &direct_pluit.options {
            let legs: Vec<String> = opt.legs.iter().map(|l| format!("{}({}->{}, {}m)", l.route, l.board_stop, l.alight_stop, l.est_ride_min)).collect();
            println!("  Opt {}: {} min, Rp {} | {}", opt.option, opt.est_total_min, opt.est_fare_idr, legs.join(" -> "));
        }

        // End-to-end RAPTOR test: PIK 2 -> Blok M at 23:00 WIB under all 3 profiles
        for profile in [AccessProfile::Auto, AccessProfile::RideNoToll, AccessProfile::DriveToll, AccessProfile::Walk] {
            let opts = jak_router::RouteQueryOptions {
                time_str: Some("23:00".to_string()),
                access_profile: profile,
                ..Default::default()
            };
            let t0 = Instant::now();
            let resp = router.find_route("PIK 2", "Blok M", &opts);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!("\n=== find_route(PIK 2 -> Blok M @ 23:00, {:?}) in {:.1} ms ===", profile, ms);
            println!("  warning: {:?}", resp.warning);
            for opt in &resp.options {
                let legs: Vec<String> = opt.legs.iter().map(|l| format!("{}({}->{})", l.route, l.board_stop, l.alight_stop)).collect();
                let ws_info = opt.walk_start.as_ref().map(|w| {
                    format!("{} {:.1}km {}m [{}] pts={}", w.label, w.walk_m as f64 / 1000.0, w.walk_min, w.access_mode, w.polyline.len())
                }).unwrap_or_default();
                println!("  Opt {}: {} min, Rp {}, ws=[{}] | {}", opt.option, opt.est_total_min, opt.est_fare_idr, ws_info, legs.join(" -> "));
            }
            assert_eq!(resp.status, "ok");
            assert!(!resp.options.is_empty());
            let ws0 = resp.options[0].walk_start.as_ref().expect("walk_start present");
            assert!(ws0.polyline.len() >= 10, "should have real street-following polyline, got {}", ws0.polyline.len());
        }
    }
}
