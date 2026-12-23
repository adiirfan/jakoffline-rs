//! Option 2 Offline Map Engine: PMTiles + MVT + tiny-skia tile rasterizer (AMOLED Black #000000
//! & Pure White #FFFFFF) + crisp live route overlay rasterizer for wgpu PageDraw compositing.

pub mod mvt;
pub mod pmtiles;
pub mod walk;

use jak_router::RouteOption;
use mvt::{decode_mvt, MvtLayer};
use pmtiles::PmTilesArchive;
use std::f64::consts::PI;
use std::path::Path;
use tiny_skia::{Color, FillRule, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Stroke, StrokeDash, Transform};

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

fn stroke_roads(pm: &mut Pixmap, layer: &MvtLayer, scale: f32, z: u8, theme: MapTheme) {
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

    // Draw minor -> major -> highway in order for clean layering
    let passes: [(&[&str], Color, f32); 3] = [
        (&["minor_road", "other", "path"], minor_c, if z >= 13 { 1.4 } else { 0.8 }),
        (&["major_road", "medium_road", "rail"], major_c, if z >= 13 { 2.6 } else { 1.7 }),
        (&["highway", "motorway", "trunk"], hwy_c, if z >= 13 { 4.0 } else { 2.8 }),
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

pub struct MapEngine {
    archive: PmTilesArchive,
}

impl MapEngine {
    pub fn open(pmtiles_path: &Path) -> Result<Self, String> {
        Ok(Self {
            archive: PmTilesArchive::open(pmtiles_path)?,
        })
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
                stroke_roads(&mut pm, roads, s, key.z, key.theme);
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

    // 2. Dashed emerald walks & skybridges
    let mut walk_segs: Vec<([f64; 2], [f64; 2])> = Vec::new();
    if let Some(ws) = &route_opt.walk_start {
        walk_segs.push((ws.from_coord, ws.to_coord));
    }
    for td in &route_opt.transfers_detail {
        if td.walk_m > 0 {
            walk_segs.push((td.from_coord, td.to_coord));
        }
    }
    if let Some(we) = &route_opt.walk_end {
        walk_segs.push((we.from_coord, we.to_coord));
    }

    let mut p_walk = Paint::default();
    p_walk.set_color(Color::from_rgba8(16, 185, 129, 255));
    p_walk.anti_alias = true;
    let walk_stroke = Stroke {
        width: 4.0 * s,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        dash: StrokeDash::new(vec![8.0 * s, 7.0 * s], 0.0),
        ..Default::default()
    };
    for (a, b) in walk_segs {
        let mut pb = PathBuilder::new();
        let (ax, ay) = to_px(a[0], a[1]);
        let (bx, by) = to_px(b[0], b[1]);
        pb.move_to(ax, ay);
        pb.line_to(bx, by);
        if let Some(path) = pb.finish() {
            pm.stroke_path(&path, &p_walk, &walk_stroke, Transform::identity(), None);
        }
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
