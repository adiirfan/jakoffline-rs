//! Zero-dependency Mapbox Vector Tile (MVT v2) protobuf decoder for Protomaps tiles.

use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct MvtFeature {
    pub geom_type: u32, // 1=Point, 2=LineString, 3=Polygon
    pub rings: Vec<Vec<[f32; 2]>>,
    pub kind: String,
    pub kind_detail: String,
    pub name: String,
}

#[derive(Clone, Debug)]
pub struct MvtLayer {
    pub name: String,
    pub extent: f32,
    pub features: Vec<MvtFeature>,
}

fn read_varint(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    while *pos < buf.len() && shift < 64 {
        let b = buf[*pos];
        *pos += 1;
        val |= ((b & 0x7F) as u64) << shift;
        if b < 0x80 {
            return Some(val);
        }
        shift += 7;
    }
    None
}

fn skip_field(buf: &[u8], pos: &mut usize, wire: u64) -> Option<()> {
    match wire {
        0 => { read_varint(buf, pos)?; }
        1 => { *pos = (*pos).checked_add(8)?; }
        2 => {
            let l = read_varint(buf, pos)? as usize;
            *pos = (*pos).checked_add(l)?;
        }
        5 => { *pos = (*pos).checked_add(4)?; }
        _ => return None,
    }
    if *pos <= buf.len() { Some(()) } else { None }
}

fn zigzag(n: u32) -> i32 {
    ((n >> 1) as i32) ^ (-((n & 1) as i32))
}

fn decode_geometry(cmds: &[u32]) -> Vec<Vec<[f32; 2]>> {
    let mut rings: Vec<Vec<[f32; 2]>> = Vec::new();
    let mut cur: Vec<[f32; 2]> = Vec::new();
    let mut cx = 0i32;
    let mut cy = 0i32;
    let mut i = 0;
    while i < cmds.len() {
        let header = cmds[i];
        i += 1;
        let cmd_id = header & 0x7;
        let count = (header >> 3) as usize;
        match cmd_id {
            1 => {
                // MoveTo
                for _ in 0..count {
                    if i + 1 >= cmds.len() { break; }
                    if !cur.is_empty() {
                        rings.push(std::mem::take(&mut cur));
                    }
                    cx += zigzag(cmds[i]);
                    cy += zigzag(cmds[i + 1]);
                    i += 2;
                    cur.push([cx as f32, cy as f32]);
                }
            }
            2 => {
                // LineTo
                for _ in 0..count {
                    if i + 1 >= cmds.len() { break; }
                    cx += zigzag(cmds[i]);
                    cy += zigzag(cmds[i + 1]);
                    i += 2;
                    cur.push([cx as f32, cy as f32]);
                }
            }
            7 => {
                // ClosePath
                if !cur.is_empty() {
                    let first = cur[0];
                    cur.push(first);
                    rings.push(std::mem::take(&mut cur));
                }
            }
            _ => break,
        }
    }
    if !cur.is_empty() {
        rings.push(cur);
    }
    rings
}

fn decode_packed_u32(slice: &[u8]) -> Vec<u32> {
    let mut out = Vec::new();
    let mut p = 0;
    while p < slice.len() {
        if let Some(v) = read_varint(slice, &mut p) {
            out.push(v as u32);
        } else {
            break;
        }
    }
    out
}

fn decode_value(slice: &[u8]) -> String {
    let mut p = 0;
    while p < slice.len() {
        let Some(tag) = read_varint(slice, &mut p) else { break };
        let field = tag >> 3;
        let wire = tag & 7;
        if field == 1 && wire == 2 {
            let Some(l) = read_varint(slice, &mut p) else { break };
            let end = (p + l as usize).min(slice.len());
            return String::from_utf8_lossy(&slice[p..end]).into_owned();
        }
        if skip_field(slice, &mut p, wire).is_none() {
            break;
        }
    }
    String::new()
}

fn decode_layer(slice: &[u8], roads_only: bool) -> Option<MvtLayer> {
    let mut name = String::new();
    let mut extent = 4096.0f32;
    let mut keys: Vec<String> = Vec::new();
    let mut vals: Vec<String> = Vec::new();
    let mut raw_feats: Vec<&[u8]> = Vec::new();

    let mut p = 0;
    while p < slice.len() {
        let tag = read_varint(slice, &mut p)?;
        let field = tag >> 3;
        let wire = tag & 7;
        match (field, wire) {
            (1, 2) => {
                let l = read_varint(slice, &mut p)? as usize;
                let end = (p + l).min(slice.len());
                name = String::from_utf8_lossy(&slice[p..end]).into_owned();
                p = end;
                if roads_only && name != "roads" {
                    return None;
                }
            }
            (2, 2) => {
                let l = read_varint(slice, &mut p)? as usize;
                let end = (p + l).min(slice.len());
                raw_feats.push(&slice[p..end]);
                p = end;
            }
            (3, 2) => {
                let l = read_varint(slice, &mut p)? as usize;
                let end = (p + l).min(slice.len());
                keys.push(String::from_utf8_lossy(&slice[p..end]).into_owned());
                p = end;
            }
            (4, 2) => {
                let l = read_varint(slice, &mut p)? as usize;
                let end = (p + l).min(slice.len());
                vals.push(decode_value(&slice[p..end]));
                p = end;
            }
            (5, 0) => {
                extent = read_varint(slice, &mut p)? as f32;
            }
            _ => {
                skip_field(slice, &mut p, wire)?;
            }
        }
    }

    // Only parse layers we actually render so tile decoding stays < 1 ms!
    if roads_only {
        if name != "roads" {
            return None;
        }
    } else if !matches!(name.as_str(), "water" | "landuse" | "buildings" | "roads" | "places") {
        return None;
    }

    let mut features = Vec::with_capacity(raw_feats.len());
    for fb in raw_feats {
        let mut geom_type = 0u32;
        let mut tags = Vec::new();
        let mut geom_cmds = Vec::new();
        let mut fp = 0;
        while fp < fb.len() {
            let Some(tag) = read_varint(fb, &mut fp) else { break };
            let field = tag >> 3;
            let wire = tag & 7;
            match (field, wire) {
                (2, 2) => {
                    let Some(l) = read_varint(fb, &mut fp) else { break };
                    let end = (fp + l as usize).min(fb.len());
                    tags = decode_packed_u32(&fb[fp..end]);
                    fp = end;
                }
                (3, 0) => {
                    geom_type = read_varint(fb, &mut fp).unwrap_or(0) as u32;
                }
                (4, 2) => {
                    let Some(l) = read_varint(fb, &mut fp) else { break };
                    let end = (fp + l as usize).min(fb.len());
                    geom_cmds = decode_packed_u32(&fb[fp..end]);
                    fp = end;
                }
                _ => {
                    if skip_field(fb, &mut fp, wire).is_none() {
                        break;
                    }
                }
            }
        }

        let mut f_kind = String::new();
        let mut f_kind_detail = String::new();
        let mut f_name = String::new();
        let mut f_name_en = String::new();
        let mut ti = 0;
        while ti + 1 < tags.len() {
            let ki = tags[ti] as usize;
            let vi = tags[ti + 1] as usize;
            if ki < keys.len() && vi < vals.len() {
                match keys[ki].as_str() {
                    "kind" => f_kind = vals[vi].clone(),
                    "kind_detail" => f_kind_detail = vals[vi].clone(),
                    "name" => f_name = vals[vi].clone(),
                    "name:en" => f_name_en = vals[vi].clone(),
                    _ => {}
                }
            }
            ti += 2;
        }
        if !f_name_en.is_empty() {
            f_name = f_name_en;
        }
        let rings = decode_geometry(&geom_cmds);
        if !rings.is_empty() {
            features.push(MvtFeature {
                geom_type,
                rings,
                kind: f_kind,
                kind_detail: f_kind_detail,
                name: f_name,
            });
        }
    }

    Some(MvtLayer { name, extent, features })
}

pub fn decode_mvt(bytes: &[u8]) -> HashMap<String, MvtLayer> {
    let mut out = HashMap::new();
    let mut p = 0;
    while p < bytes.len() {
        let Some(tag) = read_varint(bytes, &mut p) else { break };
        let field = tag >> 3;
        let wire = tag & 7;
        if field == 3 && wire == 2 {
            let Some(l) = read_varint(bytes, &mut p) else { break };
            let end = (p + l as usize).min(bytes.len());
            if let Some(layer) = decode_layer(&bytes[p..end], false) {
                out.insert(layer.name.clone(), layer);
            }
            p = end;
        } else if skip_field(bytes, &mut p, wire).is_none() {
            break;
        }
    }
    out
}

/// Fast path for street routing: skips water/landuse/buildings/places completely.
pub fn decode_mvt_roads_only(bytes: &[u8]) -> Option<MvtLayer> {
    let mut p = 0;
    while p < bytes.len() {
        let Some(tag) = read_varint(bytes, &mut p) else { break };
        let field = tag >> 3;
        let wire = tag & 7;
        if field == 3 && wire == 2 {
            let Some(l) = read_varint(bytes, &mut p) else { break };
            let end = (p + l as usize).min(bytes.len());
            if let Some(layer) = decode_layer(&bytes[p..end], true) {
                return Some(layer);
            }
            p = end;
        } else if skip_field(bytes, &mut p, wire).is_none() {
            break;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pmtiles::PmTilesArchive;
    use std::collections::BTreeMap;
    use std::path::Path;

    #[test]
    fn inspect_pmtiles_roads_kinds() {
        let p = Path::new("/home/debian/.gemini/antigravity-cli/scratch/jakoffline-rs/android/app/src/main/assets/jakarta.pmtiles");
        if !p.is_file() { return; }
        let arch = PmTilesArchive::open(p).unwrap();
        println!("PMTiles zoom range: {}..={}", arch.min_zoom, arch.max_zoom);
        // PIK 2 (-6.0399, 106.6963) to Pluit (-6.1158, 106.7904)
        for z in [12u8, 13, 14] {
            let n = 2.0_f64.powi(z as i32);
            let to_xy = |lon: f64, lat: f64| -> (u32, u32) {
                let tx = (((lon + 180.0) / 360.0) * n).floor() as u32;
                let lr = lat.to_radians();
                let ty = (((1.0 - (lr.tan() + 1.0 / lr.cos()).ln() / std::f64::consts::PI) * 0.5) * n).floor() as u32;
                (tx, ty)
            };
            let (x1, y1) = to_xy(106.6963, -6.0399);
            let (x2, y2) = to_xy(106.7904, -6.1544);
            let mut counts: BTreeMap<(String, String), usize> = BTreeMap::new();
            let mut ntiles = 0;
            let mut toll_samples = Vec::new();
            for ty in y1.min(y2)..=y1.max(y2) {
                for tx in x1.min(x2)..=x1.max(x2) {
                    if let Ok(Some(bytes)) = arch.get_tile(z, tx, ty) {
                        ntiles += 1;
                        if let Some(roads) = decode_mvt_roads_only(&bytes) {
                            for f in &roads.features {
                                if f.geom_type == 2 {
                                    *counts.entry((f.kind.clone(), f.kind_detail.clone())).or_default() += 1;
                                    if (f.name.contains("Tol") || f.kind == "highway" || f.kind_detail.contains("motorway") || f.kind_detail.contains("trunk")) && toll_samples.len() < 12 {
                                        toll_samples.push(format!("{}/{}: {}", f.kind, f.kind_detail, f.name));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            println!("\n=== z={z} ({ntiles} tiles, x={}..{}, y={}..{}) ===", x1.min(x2), x1.max(x2), y1.min(y2), y1.max(y2));
            for ((k, kd), c) in &counts {
                println!("  kind={k:14} detail={kd:18} count={c}");
            }
            println!("  highway/tol samples: {:?}", toll_samples);
        }
    }
}
