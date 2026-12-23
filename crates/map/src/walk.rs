//! 100% offline street-level A* pedestrian router & live turn-by-turn voice navigator
//! built directly on top of the bundled `jakarta.pmtiles` z=14 vector roads layer (0 MB extra data!).

use crate::mvt::decode_mvt;
use crate::pmtiles::PmTilesArchive;
use crate::tile_xy_to_lonlat;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::f64::consts::PI;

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

fn road_walk_weight(kind: &str) -> Option<f32> {
    match kind {
        "path" | "footway" | "pedestrian" | "steps" | "living_street" => Some(1.00),
        "minor_road" | "residential" | "service" | "other" | "unclassified" => Some(1.04),
        "medium_road" | "tertiary" | "secondary" => Some(1.10),
        "major_road" | "primary" => Some(1.16),
        // Never walk the user onto expressways, toll highways, rails, or ferries!
        "highway" | "motorway" | "trunk" | "rail" | "ferry" | "aeroway" => None,
        _ => Some(1.12),
    }
}

fn quant_key(lon: f64, lat: f64) -> (i64, i64) {
    // ~2.2 m grid fuses intersections and tile borders cleanly at Jakarta latitude (-6.2°)
    ((lon * 50_000.0).round() as i64, (lat * 50_000.0).round() as i64)
}

fn cell_key(lon: f64, lat: f64) -> (i64, i64) {
    // ~22 m spatial hash bucket for fast nearby intersection stitching
    ((lon * 5_000.0).floor() as i64, (lat * 5_000.0).floor() as i64)
}

/// Compute a real street-level walking route directly from `jakarta.pmtiles` z=14 roads.
pub fn compute_walk_route(
    archive: &PmTilesArchive,
    from_lon: f64,
    from_lat: f64,
    to_lon: f64,
    to_lat: f64,
    target_name: &str,
) -> WalkRoute {
    let direct_m = haversine_m(from_lon, from_lat, to_lon, to_lat);
    if direct_m < 18.0 {
        return build_direct_fallback(from_lon, from_lat, to_lon, to_lat, target_name);
    }

    // Use z=14 (highest detail: all footways, minor roads, residential streets & names)
    let z: u8 = 14;
    let (tx1, ty1) = lonlat_to_tile_u32(z, from_lon, from_lat);
    let (tx2, ty2) = lonlat_to_tile_u32(z, to_lon, to_lat);
    let span_x = tx1.abs_diff(tx2);
    let span_y = ty1.abs_diff(ty2);

    // If > ~10 km straight line, fallback cleanly rather than decoding huge tile grids
    if direct_m > 10_000.0 || span_x > 5 || span_y > 5 {
        return build_direct_fallback(from_lon, from_lat, to_lon, to_lat, target_name);
    }

    // Only expand to neighboring z=14 tiles when near a tile edge (~350 m margin),
    // avoiding decoding 9 full tiles when a 400 m walk lives inside 1-2 tiles!
    let margin_deg = 0.0035;
    let (min_tx, min_ty) = lonlat_to_tile_u32(z, from_lon.min(to_lon) - margin_deg, from_lat.max(to_lat) + margin_deg);
    let (max_tx, max_ty) = lonlat_to_tile_u32(z, from_lon.max(to_lon) + margin_deg, from_lat.min(to_lat) - margin_deg);

    let mut nodes: Vec<[f64; 2]> = Vec::with_capacity(4096);
    let mut node_road_id: Vec<u32> = Vec::with_capacity(4096);
    let mut key_to_node: HashMap<(i64, i64), usize> = HashMap::with_capacity(4096);
    let mut adj: Vec<Vec<Edge>> = Vec::with_capacity(4096);
    let mut next_road_id = 1u32;

    let get_or_add = |lon: f64,
                      lat: f64,
                      rid: u32,
                      nodes: &mut Vec<[f64; 2]>,
                      node_road_id: &mut Vec<u32>,
                      adj: &mut Vec<Vec<Edge>>,
                      map: &mut HashMap<(i64, i64), usize>|
     -> usize {
        let k = quant_key(lon, lat);
        if let Some(&id) = map.get(&k) {
            id
        } else {
            let id = nodes.len();
            nodes.push([lon, lat]);
            node_road_id.push(rid);
            adj.push(Vec::new());
            map.insert(k, id);
            id
        }
    };

    for ty in min_ty..=max_ty {
        for tx in min_tx..=max_tx {
            let Ok(Some(bytes)) = archive.get_tile(z, tx, ty) else {
                continue;
            };
            let layers = decode_mvt(&bytes);
            let Some(roads) = layers.get("roads") else {
                continue;
            };
            let ext = roads.extent as f64;
            for feat in &roads.features {
                if feat.geom_type != 2 {
                    continue;
                }
                let Some(weight) = road_walk_weight(&feat.kind) else {
                    continue;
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
                            if seg_d < 0.2 || seg_d > 1500.0 {
                                continue;
                            }
                            // Subdivide segments > 22 m so T-junctions & cross-streets connect cleanly!
                            let sub = ((seg_d / 20.0).ceil() as usize).clamp(1, 32);
                            for s in 1..=sub {
                                let t = s as f64 / sub as f64;
                                let slon = plon + (lon - plon) * t;
                                let slat = plat + (lat - plat) * t;
                                let id = get_or_add(slon, slat, rid, &mut nodes, &mut node_road_id, &mut adj, &mut key_to_node);
                                if pid != id {
                                    let d = haversine_m(nodes[pid][0], nodes[pid][1], nodes[id][0], nodes[id][1]) as f32;
                                    if d > 0.2 {
                                        let c = d * weight;
                                        adj[pid].push(Edge { to: id, dist_m: d, cost: c, street: feat.name.clone() });
                                        adj[id].push(Edge { to: pid, dist_m: d, cost: c, street: feat.name.clone() });
                                    }
                                    pid = id;
                                }
                            }
                            prev_pt = Some((lon, lat, pid));
                        } else {
                            let id = get_or_add(lon, lat, rid, &mut nodes, &mut node_road_id, &mut adj, &mut key_to_node);
                            prev_pt = Some((lon, lat, id));
                        }
                    }
                }
            }
        }
    }

    if nodes.is_empty() {
        return build_direct_fallback(from_lon, from_lat, to_lon, to_lat, target_name);
    }

    // Build spatial hash (~22 m buckets) and weld intersections / crosswalks between DIFFERENT roads within 16 m
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::with_capacity(nodes.len() / 2);
    for (id, &[lon, lat]) in nodes.iter().enumerate() {
        grid.entry(cell_key(lon, lat)).or_default().push(id);
    }

    let n_orig = nodes.len();
    for u in 0..n_orig {
        let (ulon, ulat) = (nodes[u][0], nodes[u][1]);
        let urid = node_road_id[u];
        let (cx, cy) = cell_key(ulon, ulat);
        let mut best: Option<(usize, f32)> = None;
        for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(bucket) = grid.get(&(cx + dx, cy + dy)) {
                    for &v in bucket {
                        if v <= u || node_road_id[v] == urid {
                            continue;
                        }
                        let d = haversine_m(ulon, ulat, nodes[v][0], nodes[v][1]) as f32;
                        if d <= 16.0 && best.map_or(true, |(_, bd)| d < bd) {
                            best = Some((v, d));
                        }
                    }
                }
            }
        }
        if let Some((v, d)) = best {
            if !adj[u].iter().any(|e| e.to == v) {
                let c = d * 1.15 + 2.0;
                adj[u].push(Edge { to: v, dist_m: d, cost: c, street: String::new() });
                adj[v].push(Edge { to: u, dist_m: d, cost: c, street: String::new() });
            }
        }
    }

    // Add virtual Start and Goal nodes connected to the k=6 nearest road nodes within 350 m
    let start_id = nodes.len();
    nodes.push([from_lon, from_lat]);
    adj.push(Vec::new());
    let goal_id = nodes.len();
    nodes.push([to_lon, to_lat]);
    adj.push(Vec::new());

    let connect_nearest = |src_id: usize, slon: f64, slat: f64, nodes: &[[f64; 2]], adj: &mut [Vec<Edge>], max_r: f64| {
        let mut cands: Vec<(usize, f64)> = Vec::new();
        for (id, &[lon, lat]) in nodes.iter().enumerate().take(n_orig) {
            // Fast bounding-box prefilter
            if (lon - slon).abs() > 0.004 || (lat - slat).abs() > 0.004 {
                continue;
            }
            let d = haversine_m(slon, slat, lon, lat);
            if d <= max_r {
                cands.push((id, d));
            }
        }
        cands.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
        for (id, d) in cands.into_iter().take(6) {
            let df = d as f32;
            let c = df * 1.15;
            adj[src_id].push(Edge { to: id, dist_m: df, cost: c, street: String::new() });
            adj[id].push(Edge { to: src_id, dist_m: df, cost: c, street: String::new() });
        }
    };

    connect_nearest(start_id, from_lon, from_lat, &nodes, &mut adj, 350.0);
    connect_nearest(goal_id, to_lon, to_lat, &nodes, &mut adj, 350.0);

    if adj[start_id].is_empty() || adj[goal_id].is_empty() {
        return build_direct_fallback(from_lon, from_lat, to_lon, to_lat, target_name);
    }

    // Run A* from start_id to goal_id
    let total_nodes = nodes.len();
    let mut g_score = vec![f32::INFINITY; total_nodes];
    let mut prev: Vec<Option<(usize, String, f32)>> = vec![None; total_nodes];
    let mut heap = BinaryHeap::new();

    g_score[start_id] = 0.0;
    heap.push(State {
        f: direct_m as f32,
        g: 0.0,
        node: start_id,
    });

    let mut found = false;
    while let Some(State { g, node: u, .. }) = heap.pop() {
        if u == goal_id {
            found = true;
            break;
        }
        if g > g_score[u] + 1e-3 {
            continue;
        }
        for e in &adj[u] {
            let ng = g + e.cost;
            if ng < g_score[e.to] {
                g_score[e.to] = ng;
                prev[e.to] = Some((u, e.street.clone(), e.dist_m));
                let h = haversine_m(nodes[e.to][0], nodes[e.to][1], to_lon, to_lat) as f32;
                heap.push(State { f: ng + h, g: ng, node: e.to });
            }
        }
    }

    if !found {
        return build_direct_fallback(from_lon, from_lat, to_lon, to_lat, target_name);
    }

    // Reconstruct path (nodes + edge street names + edge distances)
    let mut rev_pts: Vec<[f64; 2]> = Vec::new();
    let mut rev_streets: Vec<String> = Vec::new();
    let mut cur = goal_id;
    let mut total_m = 0.0f64;
    while cur != start_id {
        rev_pts.push(nodes[cur]);
        if let Some((p, st, dm)) = &prev[cur] {
            rev_streets.push(st.clone());
            total_m += *dm as f64;
            cur = *p;
        } else {
            break;
        }
    }
    rev_pts.push(nodes[start_id]);
    rev_pts.reverse();
    rev_streets.reverse();

    // Sanity check: if street route is absurdly > 3.5x direct distance (broken tile graph), use direct fallback
    if total_m > (direct_m * 3.5).max(direct_m + 600.0) {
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
}
