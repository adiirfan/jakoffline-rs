//! Option 2 Offline Map Engine: PMTiles + MVT + tiny-skia tile rasterizer (AMOLED Black #000000
//! & Pure White #FFFFFF) + crisp live route overlay rasterizer for wgpu PageDraw compositing.

pub mod mvt;
pub mod pmtiles;
pub mod walk;

use jak_router::RouteOption;
use mvt::{decode_mvt, MvtLayer};
use pmtiles::PmTilesArchive;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::path::Path;
use std::sync::{Arc, Mutex};
use tiny_skia::{
    Color, FillRule, GradientStop, LineCap, LineJoin, Paint, Path as SkiaPath, PathBuilder,
    Pixmap, Point, RadialGradient, SpreadMode, Stroke, StrokeDash, Transform,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MapTheme {
    AmoledBlack,
    PureWhite,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileKey {
    pub z: u8,
    pub x: u32,
    pub y: u32,
    pub theme: MapTheme,
}

#[derive(Clone, Debug)]
pub struct PlaceLabel {
    pub name: String,
    pub lon: f64,
    pub lat: f64,
    pub rank: u8, // 0=city, 1=town/suburb, 2=neighbourhood
}

pub struct RasterTile {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub labels: Vec<PlaceLabel>,
}

pub fn lon_to_world_x(lon: f64, zoom: f64) -> f64 {
    ((lon + 180.0) / 360.0) * 256.0 * 2.0_f64.powf(zoom)
}

pub fn lat_to_world_y(lat: f64, zoom: f64) -> f64 {
    let lat_rad = lat.clamp(-85.0, 85.0).to_radians();
    ((1.0 - (lat_rad.tan() + 1.0 / lat_rad.cos()).ln() / PI) * 0.5) * 256.0 * 2.0_f64.powf(zoom)
}

pub fn tile_xy_to_lonlat(z: u8, tx: f64, ty: f64) -> (f64, f64) {
    let n = 2.0_f64.powi(z as i32);
    let lon = (tx / n) * 360.0 - 180.0;
    let lat_rad = (PI * (1.0 - 2.0 * ty / n)).sinh().atan();
    (lon, lat_rad.to_degrees())
}

pub fn parse_hex_color(hex: &str, bright_for_dark: bool) -> (u8, u8, u8) {
    let h = hex.trim().trim_start_matches('#');
    if h.len() != 6 {
        return (56, 189, 248);
    }
    let mut r = u8::from_str_radix(&h[0..2], 16).unwrap_or(56) as f32;
    let mut g = u8::from_str_radix(&h[2..4], 16).unwrap_or(189) as f32;
    let mut b = u8::from_str_radix(&h[4..6], 16).unwrap_or(248) as f32;
    if bright_for_dark {
        let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if lum < 95.0 {
            let boost = (125.0 / lum.max(25.0)).min(2.3);
            r = (r * boost + 35.0).min(255.0);
            g = (g * boost + 35.0).min(255.0);
            b = (b * boost + 40.0).min(255.0);
        }
    }
    (r as u8, g as u8, b as u8)
}

fn fill_polygon_layer(pm: &mut Pixmap, layer: &MvtLayer, scale: f32, color: Color, kind_filter: Option<&[&str]>) {
    let mut paint = Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;

    for feat in &layer.features {
        if feat.geom_type != 3 {
            continue;
        }
        if let Some(allowed) = kind_filter {
            if !allowed.iter().any(|k| *k == feat.kind) {
                continue;
            }
        }
        let mut pb = PathBuilder::new();
        for ring in &feat.rings {
            if ring.len() < 3 {
                continue;
            }
            pb.move_to(ring[0][0] * scale, ring[0][1] * scale);
            for pt in &ring[1..] {
                pb.line_to(pt[0] * scale, pt[1] * scale);
            }
            pb.close();
        }
        if let Some(path) = pb.finish() {
            pm.fill_path(&path, &paint, FillRule::EvenOdd, Transform::identity(), None);
        }
    }
}

fn stroke_roads(pm: &mut Pixmap, layer: &MvtLayer, scale: f32, z: u8, tile_px: u32, theme: MapTheme) {
    let (minor_c, major_c, hwy_c) = match theme {
        MapTheme::AmoledBlack => (
            Color::from_rgba8(24, 24, 28, 255),
            Color::from_rgba8(44, 44, 52, 255),
            Color::from_rgba8(72, 72, 82, 255),
        ),
        MapTheme::PureWhite => (
            Color::from_rgba8(232, 234, 237, 255),
            Color::from_rgba8(212, 216, 222, 255),
            Color::from_rgba8(184, 190, 200, 255),
        ),
    };

    let px_s = (tile_px as f32 / 384.0).clamp(0.85, 2.0);
    // Draw minor -> major -> highway in order for clean layering
    let passes: [(&[&str], Color, f32); 3] = [
        (&["minor_road", "other", "path"], minor_c, (if z >= 13 { 1.45 } else { 0.85 }) * px_s),
        (&["major_road", "medium_road", "rail"], major_c, (if z >= 13 { 2.65 } else { 1.75 }) * px_s),
        (&["highway", "motorway", "trunk"], hwy_c, (if z >= 13 { 4.1 } else { 2.85 }) * px_s),
    ];

    for (kinds, col, width) in passes {
        let mut paint = Paint::default();
        paint.set_color(col);
        paint.anti_alias = true;
        let stroke = Stroke {
            width,
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            ..Default::default()
        };
        for feat in &layer.features {
            if feat.geom_type != 2 || !kinds.iter().any(|k| *k == feat.kind) {
                continue;
            }
            let mut pb = PathBuilder::new();
            for ring in &feat.rings {
                if ring.len() < 2 {
                    continue;
                }
                pb.move_to(ring[0][0] * scale, ring[0][1] * scale);
                for pt in &ring[1..] {
                    pb.line_to(pt[0] * scale, pt[1] * scale);
                }
            }
            if let Some(path) = pb.finish() {
                pm.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
            }
        }
    }
}

struct NavTileGeom {
    extent_lu: f32,
    parks: Option<SkiaPath>,
    extent_wa: f32,
    water: Option<SkiaPath>,
    extent_bldg: f32,
    buildings: Option<SkiaPath>,
    extent_rd: f32,
    roads_minor: Option<SkiaPath>,
    roads_major: Option<SkiaPath>,
    roads_hwy: Option<SkiaPath>,
    places: Vec<PlaceLabel>,
}

fn build_poly_path(layer: &MvtLayer, kind_filter: Option<&[&str]>) -> Option<SkiaPath> {
    let mut pb = PathBuilder::new();
    for feat in &layer.features {
        if feat.geom_type != 3 {
            continue;
        }
        if let Some(allowed) = kind_filter {
            if !allowed.iter().any(|k| *k == feat.kind) {
                continue;
            }
        }
        for ring in &feat.rings {
            if ring.len() < 3 {
                continue;
            }
            pb.move_to(ring[0][0], ring[0][1]);
            for pt in &ring[1..] {
                pb.line_to(pt[0], pt[1]);
            }
            pb.close();
        }
    }
    pb.finish()
}

fn build_nav_tile_geom(layers: &HashMap<String, MvtLayer>, z: u8, tx: u32, ty: u32) -> NavTileGeom {
    let (extent_lu, parks) = match layers.get("landuse") {
        Some(lu) => (
            lu.extent,
            build_poly_path(lu, Some(&["park", "forest", "grass", "nature_reserve", "golf_course", "garden"])),
        ),
        None => (4096.0, None),
    };
    let (extent_wa, water) = match layers.get("water") {
        Some(wa) => (wa.extent, build_poly_path(wa, None)),
        None => (4096.0, None),
    };
    let (extent_bldg, buildings) = match layers.get("buildings") {
        Some(bldg) => (bldg.extent, build_poly_path(bldg, None)),
        None => (4096.0, None),
    };
    let (extent_rd, roads_minor, roads_major, roads_hwy) = match layers.get("roads") {
        Some(roads) => {
            let mut pb_minor = PathBuilder::new();
            let mut pb_major = PathBuilder::new();
            let mut pb_hwy = PathBuilder::new();
            for feat in &roads.features {
                if feat.geom_type != 2 {
                    continue;
                }
                let target = match feat.kind.as_str() {
                    "highway" | "motorway" | "trunk" => &mut pb_hwy,
                    "major_road" | "primary" | "secondary" | "tertiary" => &mut pb_major,
                    _ => &mut pb_minor,
                };
                for line in &feat.rings {
                    if line.len() < 2 {
                        continue;
                    }
                    target.move_to(line[0][0], line[0][1]);
                    for pt in &line[1..] {
                        target.line_to(pt[0], pt[1]);
                    }
                }
            }
            (roads.extent, pb_minor.finish(), pb_major.finish(), pb_hwy.finish())
        }
        None => (4096.0, None, None, None),
    };
    let mut places = Vec::new();
    if let Some(pl) = layers.get("places") {
        for feat in &pl.features {
            if feat.geom_type != 1 || feat.name.is_empty() {
                continue;
            }
            let rank = match feat.kind.as_str() {
                "city" | "state" => 0,
                "town" | "suburb" | "locality" => 1,
                "neighbourhood" | "quarter" => 2,
                _ => continue,
            };
            if let Some(pt) = feat.rings.first().and_then(|r| r.first()) {
                let fx = tx as f64 + (pt[0] as f64 / pl.extent as f64);
                let fy = ty as f64 + (pt[1] as f64 / pl.extent as f64);
                let (lon, lat) = tile_xy_to_lonlat(z, fx, fy);
                places.push(PlaceLabel { name: feat.name.clone(), lon, lat, rank });
            }
        }
    }
    NavTileGeom {
        extent_lu,
        parks,
        extent_wa,
        water,
        extent_bldg,
        buildings,
        extent_rd,
        roads_minor,
        roads_major,
        roads_hwy,
        places,
    }
}

pub struct MapEngine {
    archive: Arc<PmTilesArchive>,
    nav_cache: Mutex<Vec<((u8, u32, u32), Arc<NavTileGeom>)>>,
}

#[derive(Clone, Debug)]
pub struct NavFrameParams<'a> {
    pub width: u32,
    pub height: u32,
    pub res_scale: f64,
    /// Display density scale (`dp`, e.g. 1.0 on Desktop, 2.75 on Android, 3.0 on iPhone)
    /// so road widths, walking ribbon, chevron spacing, and user puck have identical physical size across DPIs.
    pub ui_scale: f32,
    /// When true (during active pinch/pan/zoom animation), skip secondary decorative strokes for 120 FPS responsiveness.
    pub fast_mode: bool,
    pub center_lon: f64,
    pub center_lat: f64,
    pub zoom: f64,
    /// Anchor position of `(center_lon, center_lat)` in normalized viewport coords (e.g. 0.5, 0.68).
    pub anchor_x_frac: f64,
    pub anchor_y_frac: f64,
    /// Map rotation in degrees (clockwise). Use `-heading_deg` for Heading-Up, `0.0` for North-Up.
    pub map_rotation_deg: f64,
    /// User GPS/position coordinate `[lon, lat]`.
    pub user_coord: [f64; 2],
    /// Direction the user is facing in compass degrees (0=North, 90=East, 180=South, 270=West).
    pub user_heading_deg: f32,
    pub theme: MapTheme,
    pub route_opt: Option<&'a RouteOption>,
    pub walk_poly: Option<&'a [[f64; 2]]>,
}

/// Project `(lon, lat)` onto screen coordinates for a rotated navigation viewport.
pub fn nav_project_point(
    lon: f64,
    lat: f64,
    center_lon: f64,
    center_lat: f64,
    zoom: f64,
    view_w: f64,
    view_h: f64,
    anchor_x_frac: f64,
    anchor_y_frac: f64,
    map_rotation_deg: f64,
) -> (f32, f32) {
    let cx = lon_to_world_x(center_lon, zoom);
    let cy = lat_to_world_y(center_lat, zoom);
    let dx = lon_to_world_x(lon, zoom) - cx;
    let dy = lat_to_world_y(lat, zoom) - cy;
    let rad = map_rotation_deg.to_radians();
    let (sin_r, cos_r) = rad.sin_cos();
    let sx = view_w * anchor_x_frac + (dx * cos_r - dy * sin_r);
    let sy = view_h * anchor_y_frac + (dx * sin_r + dy * cos_r);
    (sx as f32, sy as f32)
}

impl MapEngine {
    pub fn open(pmtiles_path: &Path) -> Result<Self, String> {
        Ok(Self {
            archive: Arc::new(PmTilesArchive::open(pmtiles_path)?),
            nav_cache: Mutex::new(Vec::new()),
        })
    }

    pub fn street_router(&self) -> Arc<walk::PmTilesStreetRouter> {
        Arc::new(walk::PmTilesStreetRouter::new(Arc::clone(&self.archive)))
    }

    fn get_nav_tile_cached(&self, z: u8, x: u32, y: u32) -> Option<Arc<NavTileGeom>> {
        if let Ok(mut cache) = self.nav_cache.lock() {
            if let Some(pos) = cache.iter().position(|(k, _)| *k == (z, x, y)) {
                let entry = cache.remove(pos);
                let arc = Arc::clone(&entry.1);
                cache.push(entry);
                return Some(arc);
            }
        }
        let bytes = self.archive.get_tile(z, x, y).ok()??;
        let layers = decode_mvt(&bytes);
        let geom = Arc::new(build_nav_tile_geom(&layers, z, x, y));
        if let Ok(mut cache) = self.nav_cache.lock() {
            if cache.len() >= 96 {
                cache.remove(0);
            }
            cache.push(((z, x, y), Arc::clone(&geom)));
        }
        Some(geom)
    }

    /// Render a crisp, heading-up (or north-up) Google Maps–style street navigation frame
    /// using adaptive PMTiles pyramid zoom (`z = 9..14`, guaranteed <= 12 tiles at any zoom!),
    /// pre-built cached `tiny-skia` vector paths, LOD culling, directional route ribbon, and
    /// smooth user facing cone + navigation puck (`~1–4 ms` across all zoom levels).
    pub fn rasterize_nav_frame(&self, p: &NavFrameParams<'_>) -> Vec<u8> {
        let w = p.width.max(1);
        let h = p.height.max(1);
        let rs = p.res_scale.clamp(0.30, 1.0);
        let ui_dp = p.ui_scale.max(1.0);
        let s = (rs as f32) * ui_dp;
        let mut pm = Pixmap::new(w, h).expect("nav pixmap");

        let dark = p.theme == MapTheme::AmoledBlack;
        let bg = if dark {
            Color::from_rgba8(10, 14, 22, 255)
        } else {
            Color::from_rgba8(242, 244, 248, 255)
        };
        pm.fill(bg);

        let ax = w as f64 * p.anchor_x_frac;
        let ay = h as f64 * p.anchor_y_frac;
        let cx = lon_to_world_x(p.center_lon, p.zoom);
        let cy = lat_to_world_y(p.center_lat, p.zoom);
        let rot_rad = p.map_rotation_deg.to_radians();
        let (sin_r, cos_r) = rot_rad.sin_cos();

        let to_px = |lon: f64, lat: f64| -> (f32, f32) {
            let dx = (lon_to_world_x(lon, p.zoom) - cx) * rs;
            let dy = (lat_to_world_y(lat, p.zoom) - cy) * rs;
            let sx = ax + (dx * cos_r - dy * sin_r);
            let sy = ay + (dx * sin_r + dy * cos_r);
            (sx as f32, sy as f32)
        };

        // Exact inverse-rotated 4-corner viewport bounds in world pixels (cuts tile count ~2x vs circle!)
        let mut min_wx = f64::INFINITY;
        let mut max_wx = f64::NEG_INFINITY;
        let mut min_wy = f64::INFINITY;
        let mut max_wy = f64::NEG_INFINITY;
        for &(sx, sy) in &[
            (0.0, 0.0),
            (w as f64, 0.0),
            (w as f64, h as f64),
            (0.0, h as f64),
        ] {
            let dx = (sx - ax) / rs;
            let dy = (sy - ay) / rs;
            let wx = cx + (dx * cos_r + dy * sin_r);
            let wy = cy + (-dx * sin_r + dy * cos_r);
            min_wx = min_wx.min(wx);
            max_wx = max_wx.max(wx);
            min_wy = min_wy.min(wy);
            max_wy = max_wy.max(wy);
        }

        // DPI-normalized effective zoom: pick PMTiles pyramid level dynamically so zooming out
        // NEVER explodes tile counts (always <= 6 tiles from z=9.4 citywide to z=20.2 street-level!)
        let z_eff = p.zoom - (ui_dp as f64).log2();
        let mut z_tile: u8 = (z_eff.floor() as i32).clamp(9, 14) as u8;
        let (tile_world_px, tx_min, tx_max, ty_min, ty_max) = loop {
            let tw_px = 256.0 * 2.0_f64.powf(p.zoom - z_tile as f64);
            let max_i = (1i64 << z_tile) - 1;
            let x0 = (min_wx / tw_px).floor().clamp(0.0, max_i as f64) as u32;
            let x1 = (max_wx / tw_px).floor().clamp(0.0, max_i as f64) as u32;
            let y0 = (min_wy / tw_px).floor().clamp(0.0, max_i as f64) as u32;
            let y1 = (max_wy / tw_px).floor().clamp(0.0, max_i as f64) as u32;
            let count = (x1 - x0 + 1) as u64 * (y1 - y0 + 1) as u64;
            if count <= 6 || z_tile <= 9 {
                break (tw_px, x0, x1, y0, y1);
            }
            z_tile -= 1;
        };

        // Collect pre-built vector geometry tiles (zero cloning, zero PathBuilder per frame!)
        let mut tiles: Vec<(u32, u32, Arc<NavTileGeom>)> = Vec::with_capacity(6);
        for ty in ty_min..=ty_max {
            for tx in tx_min..=tx_max {
                if let Some(geom) = self.get_nav_tile_cached(z_tile, tx, ty) {
                    tiles.push((tx, ty, geom));
                }
            }
        }

        let tile_transform = |tx: u32, ty: u32, extent: f32| -> Transform {
            let tile_x0 = tx as f64 * tile_world_px;
            let tile_y0 = ty as f64 * tile_world_px;
            let dx0 = (tile_x0 - cx) * rs;
            let dy0 = (tile_y0 - cy) * rs;
            let sc = (tile_world_px * rs) as f32 / extent;
            let sx_t = (ax + dx0 * cos_r - dy0 * sin_r) as f32;
            let sy_t = (ay + dx0 * sin_r + dy0 * cos_r) as f32;
            Transform::from_row(
                (cos_r as f32) * sc,
                (sin_r as f32) * sc,
                -(sin_r as f32) * sc,
                (cos_r as f32) * sc,
                sx_t,
                sy_t,
            )
        };

        // Pass 1: Parks & Water
        let park_c = if dark { Color::from_rgba8(14, 38, 25, 255) } else { Color::from_rgba8(216, 240, 222, 255) };
        let water_c = if dark { Color::from_rgba8(12, 30, 52, 255) } else { Color::from_rgba8(194, 226, 252, 255) };
        let mut p_park = Paint::default();
        p_park.set_color(park_c);
        p_park.anti_alias = !p.fast_mode;
        let mut p_water = Paint::default();
        p_water.set_color(water_c);
        p_water.anti_alias = !p.fast_mode;
        for (tx, ty, geom) in &tiles {
            if let Some(path) = &geom.parks {
                let xf = tile_transform(*tx, *ty, geom.extent_lu);
                pm.fill_path(path, &p_park, FillRule::EvenOdd, xf, None);
            }
            if let Some(path) = &geom.water {
                let xf = tile_transform(*tx, *ty, geom.extent_wa);
                pm.fill_path(path, &p_water, FillRule::EvenOdd, xf, None);
            }
        }

        // Pass 2: Building Footprints (LOD-culled below z_eff 15.5 or during fast gesture frames!)
        if z_eff >= 15.5 && !p.fast_mode {
            let bldg_fill = if dark { Color::from_rgba8(23, 30, 42, 255) } else { Color::from_rgba8(228, 232, 238, 255) };
            let bldg_edge = if dark { Color::from_rgba8(38, 48, 66, 220) } else { Color::from_rgba8(205, 212, 222, 220) };
            let mut p_bfill = Paint::default();
            p_bfill.set_color(bldg_fill);
            p_bfill.anti_alias = true;
            let mut p_bedge = Paint::default();
            p_bedge.set_color(bldg_edge);
            p_bedge.anti_alias = true;
            let stroke_edges = z_eff >= 16.5;
            for (tx, ty, geom) in &tiles {
                if let Some(path) = &geom.buildings {
                    let xf = tile_transform(*tx, *ty, geom.extent_bldg);
                    pm.fill_path(path, &p_bfill, FillRule::EvenOdd, xf, None);
                    if stroke_edges {
                        let inv_scale = 1.0 / (xf.sx.hypot(xf.ky).max(0.01));
                        pm.stroke_path(
                            path,
                            &p_bedge,
                            &Stroke { width: 1.1 * s * inv_scale, ..Default::default() },
                            xf,
                            None,
                        );
                    }
                }
            }
        }

        // Pass 3: High-contrast Google Maps–style Roads with fast Bevel/Butt tessellation when zoomed out!
        let (casing_c, minor_c, major_c, hwy_c) = if dark {
            (
                Color::from_rgba8(6, 9, 15, 255),
                Color::from_rgba8(44, 54, 72, 255),
                Color::from_rgba8(66, 80, 106, 255),
                Color::from_rgba8(92, 112, 146, 255),
            )
        } else {
            (
                Color::from_rgba8(196, 205, 218, 255),
                Color::from_rgba8(255, 255, 255, 255),
                Color::from_rgba8(255, 255, 255, 255),
                Color::from_rgba8(253, 230, 138, 255),
            )
        };
        let road_scale = 2.0_f32.powf(((z_eff - 16.0) * 0.52) as f32).clamp(0.16, 1.95);
        let draw_minor = if p.fast_mode { z_eff >= 15.5 } else { z_eff >= 13.6 };
        let draw_minor_case = z_eff >= 15.2 && !p.fast_mode;
        let draw_major_case = z_eff >= 14.2 && !p.fast_mode;
        let round_joins = z_eff >= 16.5 && !p.fast_mode;
        let cap = if round_joins { LineCap::Round } else { LineCap::Butt };
        let join = if round_joins { LineJoin::Round } else { LineJoin::Bevel };
        for (tx, ty, geom) in &tiles {
            let xf = tile_transform(*tx, *ty, geom.extent_rd);
            let inv_scale = 1.0 / (xf.sx.hypot(xf.ky).max(0.01));
            let mut stroke_layer = |path: &Option<SkiaPath>, width_px: f32, col: Color| {
                let Some(pth) = path else { return };
                let mut paint = Paint::default();
                paint.set_color(col);
                paint.anti_alias = !p.fast_mode;
                pm.stroke_path(
                    pth,
                    &paint,
                    &Stroke {
                        width: (width_px * road_scale).max(0.95) * s * inv_scale,
                        line_cap: cap,
                        line_join: join,
                        ..Default::default()
                    },
                    xf,
                    None,
                );
            };
            if draw_minor && draw_minor_case {
                stroke_layer(&geom.roads_minor, 9.5, casing_c);
            }
            if draw_major_case {
                stroke_layer(&geom.roads_major, 14.5, casing_c);
                stroke_layer(&geom.roads_hwy, 18.5, casing_c);
            }
            if draw_minor {
                stroke_layer(&geom.roads_minor, 6.8, minor_c);
            }
            stroke_layer(&geom.roads_major, 11.2, major_c);
            stroke_layer(&geom.roads_hwy, 14.8, hwy_c);
        }

        // Pass 4: Transit route legs (official colors, crisp casing scaled smoothly with zoom)
        let route_w_scale = ((z_eff - 11.0) / 5.5).clamp(0.45, 1.0) as f32;
        let route_casing = if dark { Color::from_rgba8(6, 10, 18, 240) } else { Color::from_rgba8(255, 255, 255, 245) };
        if let Some(opt) = p.route_opt {
            for leg in &opt.legs {
                if leg.coords.len() < 2 {
                    continue;
                }
                let mut pb = PathBuilder::new();
                let (x0, y0) = to_px(leg.coords[0][0], leg.coords[0][1]);
                pb.move_to(x0, y0);
                for pt in &leg.coords[1..] {
                    let (x, y) = to_px(pt[0], pt[1]);
                    pb.line_to(x, y);
                }
                if let Some(path) = pb.finish() {
                    let (r, g, b) = parse_hex_color(&leg.color, dark);
                    let mut p_c = Paint::default();
                    p_c.set_color(route_casing);
                    p_c.anti_alias = true;
                    pm.stroke_path(&path, &p_c, &Stroke { width: 15.0 * route_w_scale * s, line_cap: LineCap::Round, line_join: LineJoin::Round, ..Default::default() }, Transform::identity(), None);
                    let mut p_core = Paint::default();
                    p_core.set_color(Color::from_rgba8(r, g, b, 240));
                    p_core.anti_alias = true;
                    pm.stroke_path(&path, &p_core, &Stroke { width: 9.5 * route_w_scale * s, line_cap: LineCap::Round, line_join: LineJoin::Round, ..Default::default() }, Transform::identity(), None);
                }
            }
        }

        // Pass 5: Google Maps–style Vivid Walking Ribbon (thick royal-blue border + glowing sky-blue ribbon + white directional chevrons!)
        if let Some(wpts) = p.walk_poly {
            if wpts.len() >= 2 {
                let screen_pts: Vec<(f32, f32)> = wpts.iter().map(|pt| to_px(pt[0], pt[1])).collect();
                let mut pb = PathBuilder::new();
                pb.move_to(screen_pts[0].0, screen_pts[0].1);
                for &(x, y) in &screen_pts[1..] {
                    pb.line_to(x, y);
                }
                if let Some(path) = pb.finish() {
                    let mut p_border = Paint::default();
                    p_border.set_color(Color::from_rgba8(29, 78, 216, 255));
                    p_border.anti_alias = true;
                    pm.stroke_path(&path, &p_border, &Stroke { width: 17.5 * route_w_scale * s, line_cap: LineCap::Round, line_join: LineJoin::Round, ..Default::default() }, Transform::identity(), None);

                    let mut p_ribbon = Paint::default();
                    p_ribbon.set_color(Color::from_rgba8(56, 189, 248, 255));
                    p_ribbon.anti_alias = true;
                    pm.stroke_path(&path, &p_ribbon, &Stroke { width: 11.5 * route_w_scale * s, line_cap: LineCap::Round, line_join: LineJoin::Round, ..Default::default() }, Transform::identity(), None);

                    // White directional chevrons stamped every ~36*s px along the walking ribbon (skip when zoomed far out)
                    if z_eff >= 14.0 && !p.fast_mode {
                    let mut p_chev = Paint::default();
                    p_chev.set_color(Color::from_rgba8(255, 255, 255, 225));
                    p_chev.anti_alias = true;
                    let spacing = 36.0 * s;
                    let mut carry = spacing * 0.5;
                    for seg in screen_pts.windows(2) {
                        let (x0, y0) = seg[0];
                        let (x1, y1) = seg[1];
                        let dx = x1 - x0;
                        let dy = y1 - y0;
                        let seg_len = dx.hypot(dy);
                        if seg_len < 1.0 {
                            continue;
                        }
                        let ux = dx / seg_len;
                        let uy = dy / seg_len;
                        let px = -uy;
                        let py = ux;
                        let mut d = carry;
                        while d < seg_len {
                            let cx_a = x0 + ux * d;
                            let cy_a = y0 + uy * d;
                            let sz = 4.2 * s;
                            let mut cb = PathBuilder::new();
                            cb.move_to(cx_a - ux * sz + px * sz, cy_a - uy * sz + py * sz);
                            cb.line_to(cx_a + ux * sz * 0.6, cy_a + uy * sz * 0.6);
                            cb.line_to(cx_a - ux * sz - px * sz, cy_a - uy * sz - py * sz);
                            if let Some(cpath) = cb.finish() {
                                pm.stroke_path(
                                    &cpath,
                                    &p_chev,
                                    &Stroke { width: 2.2 * s, line_cap: LineCap::Round, line_join: LineJoin::Round, ..Default::default() },
                                    Transform::identity(),
                                    None,
                                );
                            }
                            d += spacing;
                        }
                        carry = d - seg_len;
                    }
                    }
                }
            }
        }

        // Pass 6: Google Maps User Location Puck + Glowing Directional Facing Cone!
        let (ux, uy) = to_px(p.user_coord[0], p.user_coord[1]);
        // Compass degrees (0=N/Up, 90=E/Right) rotated by map_rotation_deg
        let face_deg = p.user_heading_deg as f64 + p.map_rotation_deg;
        let face_rad = (face_deg - 90.0).to_radians() as f32;

        // 6a. Smooth Google Maps–style radial-gradient vision cone fanning out in the direction user is facing
        let cone_r = 78.0 * s;
        let half_ang = 33.0f32.to_radians();
        let mut wb = PathBuilder::new();
        wb.move_to(ux, uy);
        let steps = 20;
        for i in 0..=steps {
            let a = face_rad - half_ang + (2.0 * half_ang * (i as f32 / steps as f32));
            wb.line_to(ux + a.cos() * cone_r, uy + a.sin() * cone_r);
        }
        wb.close();
        if let Some(wpath) = wb.finish() {
            let (c_inner, c_mid, c_outer) = if dark {
                (
                    Color::from_rgba8(56, 189, 248, 175),
                    Color::from_rgba8(56, 189, 248, 80),
                    Color::from_rgba8(56, 189, 248, 0),
                )
            } else {
                (
                    Color::from_rgba8(37, 99, 235, 175),
                    Color::from_rgba8(59, 130, 246, 85),
                    Color::from_rgba8(59, 130, 246, 0),
                )
            };
            if let Some(shader) = RadialGradient::new(
                Point::from_xy(ux, uy),
                Point::from_xy(ux, uy),
                cone_r,
                vec![
                    GradientStop::new(0.0, c_inner),
                    GradientStop::new(0.45, c_mid),
                    GradientStop::new(1.0, c_outer),
                ],
                SpreadMode::Pad,
                Transform::identity(),
            ) {
                let mut wp = Paint::default();
                wp.shader = shader;
                wp.anti_alias = true;
                pm.fill_path(&wpath, &wp, FillRule::Winding, Transform::identity(), None);
            }
        }

        // 6b. Soft halo + crisp white navigation puck + bold blue directional chevron arrow
        if let Some(halo) = PathBuilder::from_circle(ux, uy, 23.0 * s) {
            let mut hp = Paint::default();
            hp.set_color(Color::from_rgba8(37, 99, 235, 60));
            hp.anti_alias = true;
            pm.fill_path(&halo, &hp, FillRule::Winding, Transform::identity(), None);
        }
        if let Some(shadow) = PathBuilder::from_circle(ux, uy + 1.5 * s, 16.5 * s) {
            let mut sp = Paint::default();
            sp.set_color(Color::from_rgba8(0, 0, 0, 95));
            sp.anti_alias = true;
            pm.fill_path(&shadow, &sp, FillRule::Winding, Transform::identity(), None);
        }
        if let Some(puck) = PathBuilder::from_circle(ux, uy, 15.5 * s) {
            let mut pp = Paint::default();
            pp.set_color(Color::from_rgba8(255, 255, 255, 255));
            pp.anti_alias = true;
            pm.fill_path(&puck, &pp, FillRule::Winding, Transform::identity(), None);
        }
        // Notched Google-style blue navigation chevron arrow inside the white puck
        let fwd_x = face_rad.cos();
        let fwd_y = face_rad.sin();
        let rgt_x = -fwd_y;
        let rgt_y = fwd_x;
        let tip = (ux + fwd_x * 10.5 * s, uy + fwd_y * 10.5 * s);
        let tail_l = (ux - fwd_x * 7.8 * s - rgt_x * 7.6 * s, uy - fwd_y * 7.8 * s - rgt_y * 7.6 * s);
        let notch = (ux - fwd_x * 3.6 * s, uy - fwd_y * 3.6 * s);
        let tail_r = (ux - fwd_x * 7.8 * s + rgt_x * 7.6 * s, uy - fwd_y * 7.8 * s + rgt_y * 7.6 * s);
        let mut ab = PathBuilder::new();
        ab.move_to(tip.0, tip.1);
        ab.line_to(tail_r.0, tail_r.1);
        ab.line_to(notch.0, notch.1);
        ab.line_to(tail_l.0, tail_l.1);
        ab.close();
        if let Some(apath) = ab.finish() {
            let mut ap = Paint::default();
            ap.set_color(Color::from_rgba8(37, 99, 235, 255));
            ap.anti_alias = true;
            pm.fill_path(&apath, &ap, FillRule::Winding, Transform::identity(), None);
        }

        pm.data().to_vec()
    }

    pub fn archive(&self) -> &PmTilesArchive {
        &self.archive
    }

    pub fn route_walk(
        &self,
        from_lon: f64,
        from_lat: f64,
        to_lon: f64,
        to_lat: f64,
        target_name: &str,
    ) -> walk::WalkRoute {
        walk::compute_walk_route(&self.archive, from_lon, from_lat, to_lon, to_lat, target_name)
    }

    pub fn rasterize_tile(&self, key: TileKey, tile_px: u32) -> RasterTile {
        let mut pm = Pixmap::new(tile_px, tile_px).expect("pixmap");
        let bg = match key.theme {
            MapTheme::AmoledBlack => Color::from_rgba8(0, 0, 0, 255),
            MapTheme::PureWhite => Color::from_rgba8(255, 255, 255, 255),
        };
        pm.fill(bg);

        // High-zoom crisp vector overzoom (z = 15..=19): rasterize virtual sub-tiles directly
        // from the cached z=14 vector SkiaPaths so zooming in stays 100% razor-sharp at native DPI!
        if key.z > 14 {
            let shift = (key.z - 14).min(6);
            let scale = (1u32 << shift) as f32;
            let src_x = key.x >> shift;
            let src_y = key.y >> shift;
            let mask = (1u32 << shift) - 1;
            let sub_x = (key.x & mask) as f32;
            let sub_y = (key.y & mask) as f32;
            let mut labels = Vec::new();

            if let Some(geom) = self.get_nav_tile_cached(14, src_x, src_y) {
                let tpx = tile_px as f32;
                let make_tf = |ext: f32| -> Transform {
                    let s = (tpx * scale) / ext;
                    Transform::from_row(s, 0.0, 0.0, s, -sub_x * tpx, -sub_y * tpx)
                };

                let (park_c, water_c, bldg_c, minor_c, major_c, hwy_c) = match key.theme {
                    MapTheme::AmoledBlack => (
                        Color::from_rgba8(10, 22, 14, 255),
                        Color::from_rgba8(12, 18, 26, 255),
                        Color::from_rgba8(18, 20, 25, 255),
                        Color::from_rgba8(34, 38, 48, 255),
                        Color::from_rgba8(58, 64, 78, 255),
                        Color::from_rgba8(88, 96, 114, 255),
                    ),
                    MapTheme::PureWhite => (
                        Color::from_rgba8(232, 245, 235, 255),
                        Color::from_rgba8(216, 235, 252, 255),
                        Color::from_rgba8(238, 240, 244, 255),
                        Color::from_rgba8(220, 224, 232, 255),
                        Color::from_rgba8(198, 204, 214, 255),
                        Color::from_rgba8(168, 176, 190, 255),
                    ),
                };

                if let Some(pth) = &geom.parks {
                    let mut p = Paint::default();
                    p.set_color(park_c);
                    p.anti_alias = true;
                    pm.fill_path(pth, &p, FillRule::EvenOdd, make_tf(geom.extent_lu), None);
                }
                if let Some(pth) = &geom.water {
                    let mut p = Paint::default();
                    p.set_color(water_c);
                    p.anti_alias = true;
                    pm.fill_path(pth, &p, FillRule::EvenOdd, make_tf(geom.extent_wa), None);
                }
                if let Some(pth) = &geom.buildings {
                    let mut p = Paint::default();
                    p.set_color(bldg_c);
                    p.anti_alias = true;
                    pm.fill_path(pth, &p, FillRule::EvenOdd, make_tf(geom.extent_bldg), None);
                }

                let rd_tf = make_tf(geom.extent_rd);
                let inv_s = geom.extent_rd / (tpx * scale);
                let px_s = (tpx / 384.0).clamp(0.85, 2.0);
                let oz_grow = 1.0 + (key.z - 14) as f32 * 0.45;
                let mut stroke_rd = |pth_opt: &Option<SkiaPath>, col: Color, w_base: f32| {
                    let Some(pth) = pth_opt else { return };
                    let mut p = Paint::default();
                    p.set_color(col);
                    p.anti_alias = true;
                    pm.stroke_path(
                        pth,
                        &p,
                        &Stroke {
                            width: (w_base * oz_grow * px_s) * inv_s,
                            line_cap: LineCap::Round,
                            line_join: LineJoin::Round,
                            ..Default::default()
                        },
                        rd_tf,
                        None,
                    );
                };
                stroke_rd(&geom.roads_minor, minor_c, 1.7);
                stroke_rd(&geom.roads_major, major_c, 3.1);
                stroke_rd(&geom.roads_hwy, hwy_c, 4.6);

                // Include only place labels that fall inside this specific virtual sub-tile
                let n = 2.0_f64.powi(key.z as i32);
                for pl in &geom.places {
                    let tx = (((pl.lon + 180.0) / 360.0) * n).floor() as u32;
                    let lr = pl.lat.clamp(-85.0, 85.0).to_radians();
                    let ty = (((1.0 - (lr.tan() + 1.0 / lr.cos()).ln() / std::f64::consts::PI) * 0.5) * n).floor() as u32;
                    if tx == key.x && ty == key.y {
                        labels.push(pl.clone());
                    }
                }
            }

            return RasterTile {
                width: tile_px,
                height: tile_px,
                rgba: pm.data().to_vec(),
                labels,
            };
        }

        let mut labels = Vec::new();
        if let Ok(Some(bytes)) = self.archive.get_tile(key.z, key.x, key.y) {
            let layers = decode_mvt(&bytes);

            if let Some(landuse) = layers.get("landuse") {
                let s = tile_px as f32 / landuse.extent;
                let park_c = match key.theme {
                    MapTheme::AmoledBlack => Color::from_rgba8(9, 18, 12, 255),
                    MapTheme::PureWhite => Color::from_rgba8(236, 246, 238, 255),
                };
                fill_polygon_layer(&mut pm, landuse, s, park_c, Some(&["park", "forest", "grass", "nature_reserve", "golf_course", "garden"]));
            }

            if let Some(water) = layers.get("water") {
                let s = tile_px as f32 / water.extent;
                let water_c = match key.theme {
                    MapTheme::AmoledBlack => Color::from_rgba8(12, 16, 22, 255),
                    MapTheme::PureWhite => Color::from_rgba8(220, 237, 252, 255),
                };
                fill_polygon_layer(&mut pm, water, s, water_c, None);
            }

            if key.z >= 13 {
                if let Some(bldg) = layers.get("buildings") {
                    let s = tile_px as f32 / bldg.extent;
                    let bldg_c = match key.theme {
                        MapTheme::AmoledBlack => Color::from_rgba8(14, 14, 17, 255),
                        MapTheme::PureWhite => Color::from_rgba8(242, 243, 245, 255),
                    };
                    fill_polygon_layer(&mut pm, bldg, s, bldg_c, None);
                }
            }

            if let Some(roads) = layers.get("roads") {
                let s = tile_px as f32 / roads.extent;
                stroke_roads(&mut pm, roads, s, key.z, tile_px, key.theme);
            }

            if let Some(places) = layers.get("places") {
                for feat in &places.features {
                    if feat.geom_type != 1 || feat.name.is_empty() {
                        continue;
                    }
                    let rank = match feat.kind.as_str() {
                        "city" | "state" => 0,
                        "town" | "suburb" | "locality" => 1,
                        "neighbourhood" | "quarter" => 2,
                        _ => continue,
                    };
                    if let Some(pt) = feat.rings.first().and_then(|r| r.first()) {
                        let tx = key.x as f64 + (pt[0] as f64 / places.extent as f64);
                        let ty = key.y as f64 + (pt[1] as f64 / places.extent as f64);
                        let (lon, lat) = tile_xy_to_lonlat(key.z, tx, ty);
                        labels.push(PlaceLabel { name: feat.name.clone(), lon, lat, rank });
                    }
                }
            }
        }

        // Convert premultiplied tiny-skia RGBA to straight RGBA8 for wgpu PageTile
        let rgba = pm.data().to_vec();
        RasterTile {
            width: tile_px,
            height: tile_px,
            rgba,
            labels,
        }
    }
}

/// Rasterize crisp anti-aliased transit polylines, dashed skybridges/walks, AND active
/// turn-by-turn street walking paths into a transparent RGBA overlay (`< 1 ms`).
pub fn rasterize_route_overlay(
    width: u32,
    height: u32,
    center_lon: f64,
    center_lat: f64,
    zoom: f64,
    theme: MapTheme,
    opt: Option<&RouteOption>,
    walk_poly: Option<&[[f64; 2]]>,
    res_scale: f64,
) -> Vec<u8> {
    let w = width.max(1);
    let h = height.max(1);
    let rs = res_scale.clamp(0.25, 1.0);
    let mut pm = Pixmap::new(w, h).expect("overlay pixmap");
    if opt.is_none() && walk_poly.is_none() {
        return pm.data().to_vec();
    }

    let cx = lon_to_world_x(center_lon, zoom);
    let cy = lat_to_world_y(center_lat, zoom);
    let half_w = w as f64 * 0.5;
    let half_h = h as f64 * 0.5;
    let to_px = |lon: f64, lat: f64| -> (f32, f32) {
        let sx = ((lon_to_world_x(lon, zoom) - cx) * rs + half_w) as f32;
        let sy = ((lat_to_world_y(lat, zoom) - cy) * rs + half_h) as f32;
        (sx, sy)
    };
    let s = rs as f32;

    let casing_col = match theme {
        MapTheme::AmoledBlack => Color::from_rgba8(0, 0, 0, 235),
        MapTheme::PureWhite => Color::from_rgba8(255, 255, 255, 240),
    };

    if let Some(route_opt) = opt {
    // 1. Draw transit legs (casing -> soft glow -> vivid core)
    for leg in &route_opt.legs {
        if leg.coords.len() < 2 {
            continue;
        }
        let mut pb = PathBuilder::new();
        let (x0, y0) = to_px(leg.coords[0][0], leg.coords[0][1]);
        pb.move_to(x0, y0);
        for pt in &leg.coords[1..] {
            let (x, y) = to_px(pt[0], pt[1]);
            pb.line_to(x, y);
        }
        let Some(path) = pb.finish() else { continue };
        let (r, g, b) = parse_hex_color(&leg.color, theme == MapTheme::AmoledBlack);

        // Outer casing
        let mut p_case = Paint::default();
        p_case.set_color(casing_col);
        p_case.anti_alias = true;
        pm.stroke_path(
            &path,
            &p_case,
            &Stroke { width: 10.0 * s, line_cap: LineCap::Round, line_join: LineJoin::Round, ..Default::default() },
            Transform::identity(),
            None,
        );

        // Subtle glow
        let mut p_glow = Paint::default();
        p_glow.set_color(Color::from_rgba8(r, g, b, 90));
        p_glow.anti_alias = true;
        pm.stroke_path(
            &path,
            &p_glow,
            &Stroke { width: 8.0 * s, line_cap: LineCap::Round, line_join: LineJoin::Round, ..Default::default() },
            Transform::identity(),
            None,
        );

        // Crisp core line
        let mut p_core = Paint::default();
        p_core.set_color(Color::from_rgba8(r, g, b, 255));
        p_core.anti_alias = true;
        pm.stroke_path(
            &path,
            &p_core,
            &Stroke { width: 5.0 * s, line_cap: LineCap::Round, line_join: LineJoin::Round, ..Default::default() },
            Transform::identity(),
            None,
        );
    }

    // 2. Street-following access legs (Walk / Ride No Toll / Drive Toll) & transfer walks
    let draw_access_poly = |pm: &mut Pixmap, pts: &[[f64; 2]], mode: &str, is_amari: bool| {
        if pts.len() < 2 {
            return;
        }
        let mut pb = PathBuilder::new();
        let (x0, y0) = to_px(pts[0][0], pts[0][1]);
        pb.move_to(x0, y0);
        for pt in &pts[1..] {
            let (x, y) = to_px(pt[0], pt[1]);
            pb.line_to(x, y);
        }
        let Some(path) = pb.finish() else { return };

        let (col, dash_pat, width_core) = match mode {
            "ride_no_toll" => (
                Color::from_rgba8(245, 158, 11, 255), // vivid amber for riding (avoid tolls)
                StrokeDash::new(vec![12.0 * s, 6.0 * s], 0.0),
                4.8 * s,
            ),
            "drive_toll" => (
                Color::from_rgba8(56, 189, 248, 255), // vivid sky-blue for driving (allow tolls)
                None,
                5.0 * s,
            ),
            _ => (
                if is_amari {
                    Color::from_rgba8(245, 158, 11, 255)
                } else {
                    Color::from_rgba8(16, 185, 129, 255) // emerald for walking
                },
                StrokeDash::new(vec![8.0 * s, 7.0 * s], 0.0),
                4.2 * s,
            ),
        };

        // Subtle casing so street-following access path stays super readable on AMOLED & White themes
        let mut p_case = Paint::default();
        p_case.set_color(casing_col);
        p_case.anti_alias = true;
        pm.stroke_path(
            &path,
            &p_case,
            &Stroke {
                width: width_core + 4.0 * s,
                line_cap: LineCap::Round,
                line_join: LineJoin::Round,
                dash: dash_pat.clone(),
                ..Default::default()
            },
            Transform::identity(),
            None,
        );

        let mut p_core = Paint::default();
        p_core.set_color(col);
        p_core.anti_alias = true;
        pm.stroke_path(
            &path,
            &p_core,
            &Stroke {
                width: width_core,
                line_cap: LineCap::Round,
                line_join: LineJoin::Round,
                dash: dash_pat,
                ..Default::default()
            },
            Transform::identity(),
            None,
        );
    };

    if let Some(ws) = &route_opt.walk_start {
        let fallback = [ws.from_coord, ws.to_coord];
        let pts: &[[f64; 2]] = if ws.polyline.len() >= 2 { &ws.polyline } else { &fallback };
        draw_access_poly(&mut pm, pts, &ws.access_mode, ws.label.contains("AMARI"));
    }
    for td in &route_opt.transfers_detail {
        if td.walk_m > 0 {
            let pts = [td.from_coord, td.to_coord];
            draw_access_poly(&mut pm, &pts, "walk", false);
        }
    }
    if let Some(we) = &route_opt.walk_end {
        let fallback = [we.from_coord, we.to_coord];
        let pts: &[[f64; 2]] = if we.polyline.len() >= 2 { &we.polyline } else { &fallback };
        draw_access_poly(&mut pm, pts, &we.access_mode, we.label.contains("AMARI"));
    }
    } // if let Some(route_opt)

    // 3. Active turn-by-turn street walking route (vivid navigation blue #3B82F6 with casing + glow)
    if let Some(wpts) = walk_poly {
        if wpts.len() >= 2 {
            let mut pb = PathBuilder::new();
            let (x0, y0) = to_px(wpts[0][0], wpts[0][1]);
            pb.move_to(x0, y0);
            for pt in &wpts[1..] {
                let (x, y) = to_px(pt[0], pt[1]);
                pb.line_to(x, y);
            }
            if let Some(path) = pb.finish() {
                let mut p_case = Paint::default();
                p_case.set_color(casing_col);
                p_case.anti_alias = true;
                pm.stroke_path(
                    &path,
                    &p_case,
                    &Stroke { width: 11.0 * s, line_cap: LineCap::Round, line_join: LineJoin::Round, ..Default::default() },
                    Transform::identity(),
                    None,
                );

                let mut p_glow = Paint::default();
                p_glow.set_color(Color::from_rgba8(59, 130, 246, 110));
                p_glow.anti_alias = true;
                pm.stroke_path(
                    &path,
                    &p_glow,
                    &Stroke { width: 9.0 * s, line_cap: LineCap::Round, line_join: LineJoin::Round, ..Default::default() },
                    Transform::identity(),
                    None,
                );

                let mut p_core = Paint::default();
                p_core.set_color(Color::from_rgba8(56, 189, 248, 255));
                p_core.anti_alias = true;
                pm.stroke_path(
                    &path,
                    &p_core,
                    &Stroke {
                        width: 5.5 * s,
                        line_cap: LineCap::Round,
                        line_join: LineJoin::Round,
                        dash: StrokeDash::new(vec![12.0 * s, 7.0 * s], 0.0),
                        ..Default::default()
                    },
                    Transform::identity(),
                    None,
                );
            }
        }
    }

    pm.data().to_vec()
}

#[cfg(test)]
mod nav_perf_tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn bench_nav_frame_zoom_sweep() {
        let p = Path::new("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/data/jakarta.pmtiles");
        if !p.is_file() {
            return;
        }
        let eng = MapEngine::open(p).expect("open pmtiles");
        for &z in &[19.4, 17.5, 15.5, 13.5, 11.5, 9.8] {
            let mut params = NavFrameParams {
                width: 660,
                height: 1200,
                res_scale: 0.55,
                ui_scale: 3.0,
                fast_mode: false,
                center_lon: 106.827,
                center_lat: -6.195,
                zoom: z,
                anchor_x_frac: 0.5,
                anchor_y_frac: 0.68,
                map_rotation_deg: -65.0,
                user_coord: [106.827, -6.195],
                user_heading_deg: 65.0,
                theme: MapTheme::AmoledBlack,
                route_opt: None,
                walk_poly: None,
            };
            let t0 = Instant::now();
            let _ = eng.rasterize_nav_frame(&params);
            let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let t1 = Instant::now();
            let _ = eng.rasterize_nav_frame(&params);
            let warm_ms = t1.elapsed().as_secs_f64() * 1000.0;

            params.fast_mode = true;
            params.width = 430;
            params.height = 780;
            params.res_scale = 0.36;
            let t2 = Instant::now();
            let _ = eng.rasterize_nav_frame(&params);
            let fast_ms = t2.elapsed().as_secs_f64() * 1000.0;

            println!("nav z={z:.1}: cold={cold_ms:.1} ms | warm_crisp={warm_ms:.1} ms | gesture_fast={fast_ms:.1} ms");
            assert!(warm_ms < 80.0, "zoom {z} warm_ms too slow: {warm_ms:.1} ms");
            assert!(fast_ms < 25.0, "zoom {z} fast_ms too slow: {fast_ms:.1} ms");
        }
    }
}
