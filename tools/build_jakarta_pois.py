#!/usr/bin/env python3
"""Build the offline Jabodetabek POI Gazetteer (Overture Maps Places + OSM PMTiles POIs)
and merge it into `tj_offline.db` as `gazetteer_pois` + `gazetteer_fts` (SQLite FTS5).

Coverage: Greater Jakarta / Jabodetabek (lon 106.45..107.18, lat -6.68..-5.98).
- Overture Maps Places (monthly GeoParquet over S3 HTTP with DuckDB bbox pushdown)
- OpenStreetMap POIs & Places extracted directly from `jakarta.pmtiles` (0 extra downloads)
- Deduplicated by normalized name + ~250 m grid cell, ranked by transit destination priority.

Usage:
  # Fetch Overture + PMTiles POIs -> compact cache + merge into tj_offline.db
  python3 tools/build_jakarta_pois.py \
      --db android/app/src/main/assets/tj_offline.db \
      --pmtiles android/app/src/main/assets/jakarta.pmtiles \
      --cache /tmp/jakarta_pois_cache.tsv.gz

  # Fast merge from existing cache (used by 6-hour GTFS cron when Overture release unchanged)
  python3 tools/build_jakarta_pois.py \
      --db /tmp/tj_offline.db \
      --from-cache /tmp/jakarta_pois_cache.tsv.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sqlite3
import struct
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterable

# Greater Jakarta (Jabodetabek) bounding box
BBOX_MIN_LON = 106.45
BBOX_MAX_LON = 107.18
BBOX_MIN_LAT = -6.68
BBOX_MAX_LAT = -5.98

DEFAULT_OVERTURE_RELEASE = "2026-12-16.0"
STAC_CATALOG_URL = "https://stac.overturemaps.org/catalog.json"

# Categories that are high-value transit destinations (keep even at lower confidence >= 0.55)
MAJOR_CAT_KEYWORDS = (
    "shopping_center",
    "shopping_mall",
    "mall",
    "department_store",
    "landmark",
    "historical",
    "monument",
    "museum",
    "art_gallery",
    "beach",
    "park",
    "garden",
    "zoo",
    "aquarium",
    "theme_park",
    "amusement",
    "hospital",
    "medical_center",
    "university",
    "college",
    "campus",
    "hotel",
    "resort",
    "apartment",
    "condominium",
    "residential_building",
    "office_building",
    "commercial_building",
    "skyscraper",
    "business_center",
    "convention_center",
    "exhibition",
    "stadium",
    "arena",
    "sports_complex",
    "airport",
    "train_station",
    "subway_station",
    "light_rail",
    "bus_station",
    "ferry_terminal",
    "cinema",
    "movie_theater",
    "performing_arts",
    "theater",
    "embassy",
    "consulate",
    "government",
    "city_hall",
    "courthouse",
    "supermarket",
    "hypermarket",
    "public_market",
    "flea_market",
    "farmers_market",
    "plaza",
    "town_square",
    "mosque",
    "cathedral",
    "church",
    "temple",
    "library",
    "high_school",
    "school",
    "golf",
    "marina",
    "pier",
    "harbor",
    "water_park",
    "recreation",
)

# Noisy / non-destination names to skip
NOISE_EXACT = {
    "atm",
    "atm bca",
    "atm mandiri",
    "atm bri",
    "atm bni",
    "atm bersama",
    "atm cimb niaga",
    "toilet",
    "wc",
    "parkir",
    "parkiran",
    "parking",
    "pos satpam",
    "pos security",
    "pos kamling",
    "pos ronda",
    "mushola",
    "musholla",
    "masjid",
    "warung",
    "toko",
    "kantor",
    "rumah",
    "indomaret",
    "alfamart",
    "alfamidi",
    "lawson",
    "spbu",
    "spbu pertamina",
    "pertamina",
    "shell",
    "bp",
    "vivo",
    "agen brilink",
    "brilink",
    "jne",
    "j&t",
    "j&t express",
    "sicepat",
    "anteraja",
    "ninja xpress",
    "pos indonesia",
    "kantor pos",
    "bengkel",
    "tambal ban",
    "cuci motor",
    "cuci steam",
    "laundry",
    "pangkas rambut",
    "barbershop",
    "apotek",
    "apotik",
    "warteg",
    "warkop",
    "warkop",
    "angkringan",
    "counter pulsa",
    "konter pulsa",
    "fotocopy",
    "foto copy",
}

NOISE_PREFIXES = (
    "atm ",
    "spbu ",
    "indomaret ",
    "alfamart ",
    "alfamidi ",
    "agen brilink",
    "brilink ",
    "j&t ",
    "jne ",
    "sicepat ",
    "pos satpam ",
    "parkir ",
    "parkiran ",
    "toilet ",
    "tambal ban",
    "cuci motor",
    "cuci mobil",
    "pangkas rambut ",
    "warung ",
    "warkop ",
    "warteg ",
    "kost ",
    "kos ",
    "kosan ",
    "kontrakan ",
    "laundry ",
    "toko kelontong",
    "toko sembako",
    "toko bangunan",
    "toko besi",
    "toko plastik",
    "bengkel ",
    "salon ",
    "tukang ",
    "jual ",
    "service ",
    "servis ",
    "reparasi ",
    "penjahit ",
    "fotocopy ",
    "foto copy ",
    "percetakan ",
    "pangkalan gas",
    "depot air",
    "isi ulang air",
    "refill ",
)

RE_NON_ALNUM = re.compile(r"[^a-z0-9\s]+")
RE_SPACES = re.compile(r"\s+")
RE_MOSTLY_DIGITS = re.compile(r"^[\d\W]+$")


def normalize_name(s: str) -> str:
    s = s.lower().strip()
    s = s.replace("&", " and ").replace("'", "").replace("’", "")
    s = RE_NON_ALNUM.sub(" ", s)
    return RE_SPACES.sub(" ", s).strip()


def clean_display_name(s: str) -> str:
    s = RE_SPACES.sub(" ", s.replace("\t", " ").replace("\n", " ").replace("\r", " ")).strip()
    return s


def is_junk_poi(name: str, norm: str, cat: str) -> bool:
    if len(norm) < 3 or len(name) > 96:
        return True
    if RE_MOSTLY_DIGITS.match(norm):
        return True
    if "http://" in name.lower() or "https://" in name.lower() or "www." in name.lower():
        return True
    if norm in NOISE_EXACT:
        return True
    # Only drop noisy micro-businesses when they're NOT a major landmark/mall/hospital/campus/building
    if not is_major_category(cat):
        for pfx in NOISE_PREFIXES:
            if norm.startswith(pfx):
                return True
    return False


def is_major_category(cat: str) -> bool:
    c = (cat or "").lower()
    return any(k in c for k in MAJOR_CAT_KEYWORDS)


def category_priority(cat: str, conf: float, source: str) -> int:
    """Compute a 1..100 destination priority score so malls, landmarks, stations, hospitals,
    campuses, office towers, hotels, and beaches always outrank tiny shops inside them."""
    c = (cat or "").lower()
    base = 35
    if any(k in c for k in ("shopping_mall", "shopping_center", "department_store", "airport", "train_station", "subway_station", "theme_park", "zoo", "stadium")):
        base = 92
    elif any(k in c for k in ("landmark", "monument", "beach", "museum", "hospital", "university", "college", "convention_center", "exhibition", "harbor", "ferry_terminal", "bus_station")):
        base = 84
    elif any(k in c for k in ("office_building", "skyscraper", "commercial_building", "business_center", "hotel", "resort", "apartment", "condominium", "embassy", "park", "garden", "plaza", "town_square", "cinema", "movie_theater", "theater")):
        base = 76
    elif any(k in c for k in ("supermarket", "hypermarket", "public_market", "market", "government", "city_hall", "school", "mosque", "cathedral", "church", "temple", "library", "sports_complex", "golf", "water_park", "medical_center")):
        base = 66
    elif any(k in c for k in ("restaurant", "cafe", "coffee", "bakery", "bar", "nightclub", "food_court", "coworking", "gym", "fitness")):
        base = 52
    elif source == "pmtiles_places":
        base = 74
    elif source == "pmtiles_pois":
        base = 62

    conf_adj = int(round((min(max(conf, 0.4), 1.0) - 0.7) * 20))
    return max(1, min(100, base + conf_adj))


def short_category(cat: str) -> str:
    c = (cat or "").lower()
    if any(k in c for k in ("shopping_mall", "shopping_center", "mall", "department_store")):
        return "mall"
    if any(k in c for k in ("hospital", "medical_center", "clinic")):
        return "hospital"
    if any(k in c for k in ("university", "college", "campus", "school")):
        return "campus"
    if any(k in c for k in ("hotel", "resort", "hostel")):
        return "hotel"
    if any(k in c for k in ("apartment", "condominium", "residential")):
        return "apartment"
    if any(k in c for k in ("office", "skyscraper", "commercial_building", "business_center", "coworking")):
        return "office"
    if any(k in c for k in ("beach", "park", "garden", "zoo", "theme_park", "water_park", "golf")):
        return "park"
    if any(k in c for k in ("museum", "landmark", "monument", "art_gallery", "historical", "plaza", "town_square", "cinema", "theater", "stadium", "convention")):
        return "landmark"
    if any(k in c for k in ("airport", "train_station", "subway_station", "bus_station", "ferry", "harbor", "marina")):
        return "station"
    if any(k in c for k in ("supermarket", "hypermarket", "market")):
        return "market"
    if any(k in c for k in ("mosque", "church", "cathedral", "temple")):
        return "worship"
    if any(k in c for k in ("embassy", "government", "city_hall", "courthouse")):
        return "government"
    if any(k in c for k in ("restaurant", "cafe", "coffee", "bakery", "bar", "food")):
        return "dining"
    return "place"


def detect_latest_overture_release() -> str:
    try:
        req = urllib.request.Request(STAC_CATALOG_URL, headers={"User-Agent": "JakOffline-POI-Builder/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        latest = data.get("latest")
        if isinstance(latest, str) and len(latest) >= 8:
            return latest
    except Exception as e:
        print(f"[poi] STAC lookup fallback ({e}); using {DEFAULT_OVERTURE_RELEASE}", file=sys.stderr)
    return DEFAULT_OVERTURE_RELEASE


def fetch_overture_pois(release: str) -> list[tuple[str, str, str, float, float, int]]:
    import duckdb

    t0 = time.time()
    url = f"s3://overturemaps-us-west-2/release/{release}/theme=places/type=place/*"
    print(f"[poi] Querying Overture Maps {release} for Jabodetabek bbox...")
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial; INSTALL httpfs; LOAD httpfs; SET s3_region='us-west-2';")

    # Fetch all open Jabodetabek places with confidence >= 0.55 (we filter by category+confidence in Python)
    rows = con.execute(
        f"""
        SELECT
            names.primary AS name,
            COALESCE(taxonomy.primary, basic_category, '') AS cat,
            ST_Y(geometry) AS lat,
            ST_X(geometry) AS lon,
            COALESCE(confidence, 0.70) AS conf,
            COALESCE(addresses[1].locality, '') AS locality
        FROM read_parquet('{url}', hive_partitioning=1)
        WHERE bbox.xmin >= {BBOX_MIN_LON} AND bbox.xmax <= {BBOX_MAX_LON}
          AND bbox.ymin >= {BBOX_MIN_LAT} AND bbox.ymax <= {BBOX_MAX_LAT}
          AND names.primary IS NOT NULL
          AND (operating_status IS NULL OR operating_status = 'open')
          AND COALESCE(confidence, 0.0) >= 0.55
        """
    ).fetchall()
    print(f"[poi] Overture raw rows fetched: {len(rows):,} in {time.time()-t0:.1f}s")

    out: list[tuple[str, str, str, float, float, int]] = []
    for raw_name, cat, lat, lon, conf, _loc in rows:
        if not raw_name or lat is None or lon is None:
            continue
        cat_s = str(cat or "")
        conf_f = float(conf or 0.7)
        major = is_major_category(cat_s)
        # Keep ALL major destinations >= 0.55, dining/cafes/gyms/coworking >= 0.78, other venues >= 0.88
        if not major:
            sc_tmp = short_category(cat_s)
            min_c = 0.78 if sc_tmp == "dining" else 0.88
            if conf_f < min_c:
                continue
        name = clean_display_name(str(raw_name))
        norm = normalize_name(name)
        if is_junk_poi(name, norm, cat_s):
            continue
        prio = category_priority(cat_s, conf_f, "overture")
        out.append((name, norm, short_category(cat_s), round(float(lat), 5), round(float(lon), 5), prio))
    print(f"[poi] Overture kept after quality filter: {len(out):,}")
    return out


def fetch_osm_named_buildings() -> list[tuple[str, str, str, float, float, int]]:
    """Fetch named Jabodetabek buildings (office towers, skyscrapers, malls, apartments,
    hospitals, campuses) from OpenStreetMap Overpass API so major landmarks like Treasury Tower,
    Wisma 46, Pacific Century Place, Sequis Tower, Gama Tower, and Capital Place are all indexed."""
    t0 = time.time()
    query = (
        "[out:json][timeout:60];"
        "("
        f'way["building"]["name"]({BBOX_MIN_LAT},{BBOX_MIN_LON},{BBOX_MAX_LAT},{BBOX_MAX_LON});'
        f'relation["building"]["name"]({BBOX_MIN_LAT},{BBOX_MIN_LON},{BBOX_MAX_LAT},{BBOX_MAX_LON});'
        ");"
        "out center tags;"
    )
    print("[poi] Fetching named Jabodetabek buildings from OSM Overpass API...")
    req = urllib.request.Request(
        "https://overpass-api.de/api/interpreter",
        data=urllib.parse.urlencode({"data": query}).encode("utf-8"),
        headers={"User-Agent": "JakOffline-POI-Builder/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"[poi] Warning: OSM Overpass buildings fetch failed ({e}); continuing without buildings.", file=sys.stderr)
        return []

    els = data.get("elements", [])
    out: list[tuple[str, str, str, float, float, int]] = []
    for el in els:
        tags = el.get("tags") or {}
        raw_name = tags.get("name")
        center = el.get("center") or {}
        lat, lon = center.get("lat"), center.get("lon")
        if not raw_name or lat is None or lon is None:
            continue
        bldg = (tags.get("building") or "").lower()
        amen = (tags.get("amenity") or tags.get("shop") or tags.get("tourism") or tags.get("office") or "").lower()
        cat_raw = f"{bldg} {amen}".strip()
        name = clean_display_name(str(raw_name))
        norm = normalize_name(name)
        if is_junk_poi(name, norm, cat_raw):
            continue
        # High priority for major office/commercial/mall/hospital/hotel/campus/apartment buildings
        if any(k in cat_raw for k in ("mall", "shopping", "department_store")):
            cat, prio = "mall", 94
        elif any(k in cat_raw for k in ("hospital", "clinic")):
            cat, prio = "hospital", 88
        elif any(k in cat_raw for k in ("university", "college", "school")):
            cat, prio = "campus", 82
        elif any(k in cat_raw for k in ("office", "commercial", "skyscraper", "tower")):
            cat, prio = "office", 86
        elif any(k in cat_raw for k in ("hotel", "resort")):
            cat, prio = "hotel", 82
        elif any(k in cat_raw for k in ("apartments", "residential", "condominium")):
            cat, prio = "apartment", 80
        elif any(k in cat_raw for k in ("mosque", "church", "cathedral", "temple")):
            cat, prio = "worship", 72
        elif any(k in cat_raw for k in ("government", "public", "civic", "embassy")):
            cat, prio = "government", 80
        elif any(k in cat_raw for k in ("museum", "theatre", "cinema", "stadium", "attraction")):
            cat, prio = "landmark", 88
        else:
            cat, prio = short_category(cat_raw), 74
        # Boost iconic named towers/plazas/wisma/menara/mall even if tagged building=yes
        if any(w in norm for w in ("tower", "menara", "wisma", "plaza", "mall", "apartemen", "residence", "center", "centre", "building", "gedung", "square")):
            prio = max(prio, 84)
        out.append((name, norm, cat, round(float(lat), 5), round(float(lon), 5), prio))
    print(f"[poi] OSM named buildings extracted: {len(out):,} (from {len(els):,}) in {time.time()-t0:.1f}s")
    return out


# --- Minimal zero-dependency PMTiles v3 + MVT v2 POI extractor ---
def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    n = len(buf)
    while pos < n and shift < 64:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if b < 0x80:
            return val, pos
        shift += 7
    return val, pos


def _skip_field(buf: bytes, pos: int, wire: int) -> int:
    if wire == 0:
        _, pos = _read_varint(buf, pos)
    elif wire == 1:
        pos += 8
    elif wire == 2:
        l, pos = _read_varint(buf, pos)
        pos += l
    elif wire == 5:
        pos += 4
    else:
        return len(buf)
    return pos


def _tile_id_to_zxy(tile_id: int) -> tuple[int, int, int]:
    z = 0
    acc = 0
    while True:
        cnt = 1 << (2 * z)
        if tile_id < acc + cnt:
            break
        acc += cnt
        z += 1
    d = tile_id - acc
    n = 1 << z
    tx = 0
    ty = 0
    s = 1
    while s < n:
        rx = 1 & (d // 2)
        ry = 1 & (d ^ rx)
        if ry == 0:
            if rx == 1:
                tx = s - 1 - tx
                ty = s - 1 - ty
            tx, ty = ty, tx
        tx += s * rx
        ty += s * ry
        d //= 4
        s *= 2
    return z, tx, ty


def _tile_xy_to_lonlat(z: int, fx: float, fy: float) -> tuple[float, float]:
    n = float(1 << z)
    lon = (fx / n) * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * fy / n))))
    return lon, lat


def _decode_pmtiles_dir(raw: bytes) -> list[tuple[int, int, int, int]]:
    pos = 0
    n, pos = _read_varint(raw, pos)
    tids = []
    last = 0
    for _ in range(n):
        d, pos = _read_varint(raw, pos)
        last += d
        tids.append(last)
    runs = []
    for _ in range(n):
        r, pos = _read_varint(raw, pos)
        runs.append(r)
    lens = []
    for _ in range(n):
        l, pos = _read_varint(raw, pos)
        lens.append(l)
    entries = []
    prev_end = 0
    for i in range(n):
        tmp, pos = _read_varint(raw, pos)
        off = prev_end if (tmp == 0 and i > 0) else max(0, tmp - 1)
        prev_end = off + lens[i]
        entries.append((tids[i], off, lens[i], runs[i]))
    return entries


def _decode_mvt_value(buf: bytes) -> str:
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field, wire = tag >> 3, tag & 7
        if field == 1 and wire == 2:
            l, pos = _read_varint(buf, pos)
            return buf[pos : pos + l].decode("utf-8", errors="ignore")
        pos = _skip_field(buf, pos, wire)
    return ""


def _decode_packed_u32(buf: bytes) -> list[int]:
    out = []
    pos = 0
    n = len(buf)
    while pos < n:
        v, pos = _read_varint(buf, pos)
        out.append(v)
    return out


def _zigzag(v: int) -> int:
    return (v >> 1) ^ (-(v & 1))


def _decode_mvt_points(tile_bytes: bytes, z: int, tx: int, ty: int) -> list[tuple[str, str, str, float, float]]:
    out = []
    pos = 0
    n = len(tile_bytes)
    while pos < n:
        tag, pos = _read_varint(tile_bytes, pos)
        field, wire = tag >> 3, tag & 7
        if field == 3 and wire == 2:
            l, pos = _read_varint(tile_bytes, pos)
            layer = tile_bytes[pos : pos + l]
            pos += l
            # Parse layer
            lpos = 0
            ln = len(layer)
            lname = ""
            extent = 4096.0
            keys: list[str] = []
            vals: list[str] = []
            raw_feats: list[bytes] = []
            while lpos < ln:
                ltag, lpos = _read_varint(layer, lpos)
                lf, lw = ltag >> 3, ltag & 7
                if lf == 1 and lw == 2:
                    sl, lpos = _read_varint(layer, lpos)
                    lname = layer[lpos : lpos + sl].decode("utf-8", errors="ignore")
                    lpos += sl
                    if lname not in ("pois", "places"):
                        break
                elif lf == 2 and lw == 2:
                    sl, lpos = _read_varint(layer, lpos)
                    raw_feats.append(layer[lpos : lpos + sl])
                    lpos += sl
                elif lf == 3 and lw == 2:
                    sl, lpos = _read_varint(layer, lpos)
                    keys.append(layer[lpos : lpos + sl].decode("utf-8", errors="ignore"))
                    lpos += sl
                elif lf == 4 and lw == 2:
                    sl, lpos = _read_varint(layer, lpos)
                    vals.append(_decode_mvt_value(layer[lpos : lpos + sl]))
                    lpos += sl
                elif lf == 5 and lw == 0:
                    ev, lpos = _read_varint(layer, lpos)
                    extent = float(ev)
                else:
                    lpos = _skip_field(layer, lpos, lw)
            if lname not in ("pois", "places"):
                continue
            for fb in raw_feats:
                fp = 0
                fn = len(fb)
                gtype = 0
                tags: list[int] = []
                gcmds: list[int] = []
                while fp < fn:
                    ftag, fp = _read_varint(fb, fp)
                    ff, fw = ftag >> 3, ftag & 7
                    if ff == 2 and fw == 2:
                        sl, fp = _read_varint(fb, fp)
                        tags = _decode_packed_u32(fb[fp : fp + sl])
                        fp += sl
                    elif ff == 3 and fw == 0:
                        gtype, fp = _read_varint(fb, fp)
                    elif ff == 4 and fw == 2:
                        sl, fp = _read_varint(fb, fp)
                        gcmds = _decode_packed_u32(fb[fp : fp + sl])
                        fp += sl
                    else:
                        fp = _skip_field(fb, fp, fw)
                if gtype != 1 or len(gcmds) < 3:
                    continue
                name = ""
                kind = ""
                kind_detail = ""
                for i in range(0, len(tags) - 1, 2):
                    ki, vi = tags[i], tags[i + 1]
                    if ki < len(keys) and vi < len(vals):
                        k = keys[ki]
                        if k == "name":
                            name = vals[vi]
                        elif k == "kind":
                            kind = vals[vi]
                        elif k == "kind_detail":
                            kind_detail = vals[vi]
                if not name:
                    continue
                # First MoveTo point
                if (gcmds[0] & 0x7) == 1:
                    px = _zigzag(gcmds[1])
                    py = _zigzag(gcmds[2])
                    lon, lat = _tile_xy_to_lonlat(z, tx + px / extent, ty + py / extent)
                    out.append((lname, name, kind_detail or kind, lat, lon))
        else:
            pos = _skip_field(tile_bytes, pos, wire)
    return out


def extract_pmtiles_osm_pois(pmtiles_path: Path) -> list[tuple[str, str, str, float, float, int]]:
    t0 = time.time()
    out: list[tuple[str, str, str, float, float, int]] = []
    with pmtiles_path.open("rb") as f:
        hdr = f.read(127)
        root_off, root_len, _meta_off, _meta_len, leaf_off, _leaf_len, tile_off, _tile_len = struct.unpack_from(
            "<QQQQQQQQ", hdr, 8
        )
        int_comp = hdr[97]
        tile_comp = hdr[98]

        def decomp(raw: bytes, comp: int) -> bytes:
            return gzip.decompress(raw) if comp == 2 else raw

        f.seek(root_off)
        root_entries = _decode_pmtiles_dir(decomp(f.read(root_len), int_comp))

        # Gather all z=14 tiles (highest OSM POI detail!)
        z14_tiles: list[tuple[int, int, int, int, int]] = []

        def walk_entries(entries: list[tuple[int, int, int, int]]) -> None:
            for tid, off, length, run in entries:
                if run == 0:
                    f.seek(leaf_off + off)
                    sub = _decode_pmtiles_dir(decomp(f.read(length), int_comp))
                    walk_entries(sub)
                else:
                    for k in range(run):
                        z, tx, ty = _tile_id_to_zxy(tid + k)
                        if z == 14:
                            z14_tiles.append((z, tx, ty, off, length))

        walk_entries(root_entries)
        print(f"[poi] Scanning {len(z14_tiles):,} z=14 PMTiles tiles for OSM POIs & places...")

        for z, tx, ty, off, length in z14_tiles:
            f.seek(tile_off + off)
            raw = decomp(f.read(length), tile_comp)
            for lname, raw_name, kind, lat, lon in _decode_mvt_points(raw, z, tx, ty):
                if not (BBOX_MIN_LAT <= lat <= BBOX_MAX_LAT and BBOX_MIN_LON <= lon <= BBOX_MAX_LON):
                    continue
                name = clean_display_name(raw_name)
                norm = normalize_name(name)
                if is_junk_poi(name, norm, kind):
                    continue
                src = "pmtiles_places" if lname == "places" else "pmtiles_pois"
                prio = category_priority(kind, 0.85, src)
                cat = "district" if lname == "places" else short_category(kind)
                out.append((name, norm, cat, round(lat, 5), round(lon, 5), prio))
    print(f"[poi] PMTiles OSM POIs & places extracted: {len(out):,} in {time.time()-t0:.1f}s")
    return out


def deduplicate_pois(
    records: Iterable[tuple[str, str, str, float, float, int]],
    max_pois: int = 120_000,
) -> list[tuple[str, str, str, float, float, int]]:
    """Deduplicate by (normalized_name, ~250m grid cell), keeping highest priority."""
    best: dict[tuple[str, int, int], tuple[str, str, str, float, float, int]] = {}
    for rec in records:
        name, norm, cat, lat, lon, prio = rec
        gx = int(round(lon * 400.0))  # ~275 m cell
        gy = int(round(lat * 400.0))
        key = (norm, gx, gy)
        prev = best.get(key)
        if prev is None or prio > prev[5]:
            best[key] = rec

    rows = list(best.values())
    # Sort highest priority first, then shorter/cleaner canonical names
    rows.sort(key=lambda r: (-r[5], len(r[1]), r[1]))
    if len(rows) > max_pois:
        rows = rows[:max_pois]
    return rows


def save_cache(path: Path, release: str, rows: list[tuple[str, str, str, float, float, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=9) as f:
        f.write(f"#overture_release={release}\n")
        for name, norm, cat, lat, lon, prio in rows:
            f.write(f"{name}\t{norm}\t{cat}\t{lat:.5f}\t{lon:.5f}\t{prio}\n")
    print(f"[poi] Saved cache {path} ({path.stat().st_size / 1e6:.2f} MB, {len(rows):,} POIs)")


def load_cache(path: Path) -> tuple[str, list[tuple[str, str, str, float, float, int]]]:
    release = DEFAULT_OVERTURE_RELEASE
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#overture_release="):
                release = line.split("=", 1)[1].strip()
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 6:
                rows.append((parts[0], parts[1], parts[2], float(parts[3]), float(parts[4]), int(parts[5])))
    print(f"[poi] Loaded {len(rows):,} POIs from cache {path} (overture={release})")
    return release, rows


def merge_into_db(db_path: Path, release: str, rows: list[tuple[str, str, str, float, float, int]]) -> None:
    t0 = time.time()
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("DROP TABLE IF EXISTS gazetteer_fts")
        conn.execute("DROP TABLE IF EXISTS gazetteer_pois")
        conn.execute(
            """
            CREATE TABLE gazetteer_pois (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                norm TEXT NOT NULL,
                category TEXT NOT NULL,
                lat REAL NOT NULL,
                lon REAL NOT NULL,
                priority INTEGER NOT NULL
            )
            """
        )
        conn.executemany(
            "INSERT INTO gazetteer_pois (name, norm, category, lat, lon, priority) VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.execute("CREATE INDEX idx_gazetteer_norm ON gazetteer_pois(norm)")
        # External-content FTS5 index avoids storing text twice!
        conn.execute(
            """
            CREATE VIRTUAL TABLE gazetteer_fts USING fts5(
                norm,
                content='gazetteer_pois',
                content_rowid='id',
                tokenize='unicode61 remove_diacritics 2'
            )
            """
        )
        conn.execute("INSERT INTO gazetteer_fts(gazetteer_fts) VALUES('rebuild')")
        conn.execute("INSERT INTO gazetteer_fts(gazetteer_fts) VALUES('optimize')")
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('gazetteer_count', ?)",
            (str(len(rows)),),
        )
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('overture_release', ?)",
            (release,),
        )
        conn.commit()
        conn.execute("VACUUM")
        conn.commit()
    finally:
        conn.close()
    print(
        f"[poi] Merged {len(rows):,} gazetteer POIs + FTS5 into {db_path} "
        f"({db_path.stat().st_size / 1e6:.2f} MB) in {time.time()-t0:.1f}s"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Jabodetabek Overture + OSM POI gazetteer into tj_offline.db")
    ap.add_argument("--db", type=Path, required=True, help="Target tj_offline.db path")
    ap.add_argument("--pmtiles", type=Path, default=None, help="Optional jakarta.pmtiles to extract OSM POIs/places")
    ap.add_argument("--cache", type=Path, default=None, help="Write deduplicated POI cache (.tsv.gz)")
    ap.add_argument("--from-cache", type=Path, default=None, help="Skip Overture fetch and load from .tsv.gz cache")
    ap.add_argument("--overture-release", type=str, default=None, help="Override Overture release (default: latest STAC)")
    ap.add_argument("--add-osm-buildings", action="store_true", help="Also fetch & merge named OSM buildings (Overpass) into cache/DB")
    ap.add_argument("--max-pois", type=int, default=110_000, help="Max deduplicated POIs to store (keeps DB compact)")
    args = ap.parse_args()

    if args.from_cache and args.from_cache.is_file():
        release, rows = load_cache(args.from_cache)
        if args.add_osm_buildings:
            combined = list(rows)
            combined.extend(fetch_osm_named_buildings())
            rows = deduplicate_pois(combined, max_pois=args.max_pois)
            print(f"[poi] Deduplicated final Jabodetabek POI gazetteer (+OSM buildings): {len(rows):,} entries")
            if args.cache:
                save_cache(args.cache, release, rows)
    else:
        release = args.overture_release or detect_latest_overture_release()
        combined = fetch_overture_pois(release)
        if args.pmtiles and args.pmtiles.is_file():
            combined.extend(extract_pmtiles_osm_pois(args.pmtiles))
        if args.add_osm_buildings:
            combined.extend(fetch_osm_named_buildings())
        rows = deduplicate_pois(combined, max_pois=args.max_pois)
        print(f"[poi] Deduplicated final Jabodetabek POI gazetteer: {len(rows):,} entries")
        if args.cache:
            save_cache(args.cache, release, rows)

    merge_into_db(args.db, release, rows)


if __name__ == "__main__":
    main()
