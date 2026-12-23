//! Minimal, zero-async pure-Rust PMTiles v3 archive reader (local file, gzip-aware).

use flate2::read::GzDecoder;
use std::fs::File;
use std::io::Read;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::Path;

#[derive(Clone, Copy, Debug)]
struct DirEntry {
    tile_id: u64,
    offset: u64,
    length: u32,
    run_length: u32,
}

pub struct PmTilesArchive {
    file: File,
    tile_data_offset: u64,
    leaf_dir_offset: u64,
    internal_compression: u8,
    tile_compression: u8,
    pub min_zoom: u8,
    pub max_zoom: u8,
    root_entries: Vec<DirEntry>,
}

fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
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

fn decompress(bytes: &[u8], comp: u8) -> Result<Vec<u8>, String> {
    match comp {
        0 | 1 => Ok(bytes.to_vec()),
        2 => {
            let mut dec = GzDecoder::new(bytes);
            let mut out = Vec::new();
            dec.read_to_end(&mut out).map_err(|e| format!("gzip decode: {e}"))?;
            Ok(out)
        }
        other => Err(format!("unsupported PMTiles compression: {other}")),
    }
}

fn decode_directory(bytes: &[u8]) -> Result<Vec<DirEntry>, String> {
    let mut pos = 0;
    let n = read_varint(bytes, &mut pos).ok_or("bad dir len")? as usize;
    let mut tile_ids = Vec::with_capacity(n);
    let mut last_id = 0u64;
    for _ in 0..n {
        let delta = read_varint(bytes, &mut pos).ok_or("bad tile_id")?;
        last_id = last_id.wrapping_add(delta);
        tile_ids.push(last_id);
    }
    let mut run_lengths = Vec::with_capacity(n);
    for _ in 0..n {
        run_lengths.push(read_varint(bytes, &mut pos).ok_or("bad run_len")? as u32);
    }
    let mut lengths = Vec::with_capacity(n);
    for _ in 0..n {
        lengths.push(read_varint(bytes, &mut pos).ok_or("bad length")? as u32);
    }
    let mut entries = Vec::with_capacity(n);
    let mut prev_end = 0u64;
    for i in 0..n {
        let tmp = read_varint(bytes, &mut pos).ok_or("bad offset")?;
        let offset = if tmp == 0 && i > 0 { prev_end } else { tmp.saturating_sub(1) };
        prev_end = offset + lengths[i] as u64;
        entries.push(DirEntry {
            tile_id: tile_ids[i],
            offset,
            length: lengths[i],
            run_length: run_lengths[i],
        });
    }
    Ok(entries)
}

fn rotate(n: u64, x: &mut u64, y: &mut u64, rx: u64, ry: u64) {
    if ry == 0 {
        if rx == 1 {
            *x = n - 1 - *x;
            *y = n - 1 - *y;
        }
        std::mem::swap(x, y);
    }
}

pub fn zxy_to_tile_id(z: u8, x: u32, y: u32) -> u64 {
    if z == 0 {
        return 0;
    }
    let mut acc = 0u64;
    for lvl in 0..z {
        acc += 1u64 << (2 * lvl);
    }
    let n = 1u64 << z;
    let mut tx = x as u64;
    let mut ty = y as u64;
    let mut d = 0u64;
    let mut s = n >> 1;
    while s > 0 {
        let rx = if (tx & s) > 0 { 1 } else { 0 };
        let ry = if (ty & s) > 0 { 1 } else { 0 };
        d += s * s * ((3 * rx) ^ ry);
        rotate(n, &mut tx, &mut ty, rx, ry);
        s >>= 1;
    }
    acc + d
}

fn find_entry(entries: &[DirEntry], tile_id: u64) -> Option<DirEntry> {
    let mut lo = 0usize;
    let mut hi = entries.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if entries[mid].tile_id <= tile_id {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo == 0 {
        return None;
    }
    let e = entries[lo - 1];
    if e.run_length == 0 {
        return Some(e); // leaf directory pointer
    }
    if tile_id < e.tile_id + e.run_length as u64 {
        Some(e)
    } else {
        None
    }
}

impl PmTilesArchive {
    fn read_at_exact(&self, offset: u64, buf: &mut [u8]) -> Result<(), String> {
        #[cfg(unix)]
        {
            self.file
                .read_exact_at(buf, offset)
                .map_err(|e| format!("pread @{offset}: {e}"))
        }
        #[cfg(not(unix))]
        {
            let _ = (offset, buf);
            Err("unsupported non-unix platform".to_string())
        }
    }

    pub fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open pmtiles {}: {e}", path.display()))?;
        let mut hdr = [0u8; 127];
        #[cfg(unix)]
        file.read_exact_at(&mut hdr, 0).map_err(|e| format!("read header: {e}"))?;
        if &hdr[0..7] != b"PMTiles" || hdr[7] != 3 {
            return Err("invalid PMTiles v3 header".to_string());
        }
        let root_off = read_u64_le(&hdr, 8);
        let root_len = read_u64_le(&hdr, 16) as usize;
        let leaf_dir_offset = read_u64_le(&hdr, 40);
        let tile_data_offset = read_u64_le(&hdr, 56);
        let internal_compression = hdr[97];
        let tile_compression = hdr[98];
        let min_zoom = hdr[100];
        let max_zoom = hdr[101];

        let mut root_raw = vec![0u8; root_len];
        #[cfg(unix)]
        file.read_exact_at(&mut root_raw, root_off).map_err(|e| format!("read root: {e}"))?;
        let root_dec = decompress(&root_raw, internal_compression)?;
        let root_entries = decode_directory(&root_dec)?;

        Ok(Self {
            file,
            tile_data_offset,
            leaf_dir_offset,
            internal_compression,
            tile_compression,
            min_zoom,
            max_zoom,
            root_entries,
        })
    }

    pub fn get_tile(&self, z: u8, x: u32, y: u32) -> Result<Option<Vec<u8>>, String> {
        let tile_id = zxy_to_tile_id(z, x, y);
        let mut cur_entries = &self.root_entries[..];
        let mut owned_leaf: Vec<DirEntry>;

        for _ in 0..4 {
            let Some(e) = find_entry(cur_entries, tile_id) else {
                return Ok(None);
            };
            if e.run_length > 0 {
                let mut raw = vec![0u8; e.length as usize];
                self.read_at_exact(self.tile_data_offset + e.offset, &mut raw)?;
                let dec = decompress(&raw, self.tile_compression)?;
                return Ok(Some(dec));
            }
            // Traverse leaf directory
            let mut raw = vec![0u8; e.length as usize];
            self.read_at_exact(self.leaf_dir_offset + e.offset, &mut raw)?;
            let dec = decompress(&raw, self.internal_compression)?;
            owned_leaf = decode_directory(&dec)?;
            cur_entries = &owned_leaf[..];
        }
        Ok(None)
    }
}
