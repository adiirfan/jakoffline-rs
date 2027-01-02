#!/usr/bin/env python3
"""Compile official TransJakarta GTFS + curated Jakarta POIs into a single SQLite DB."""

import argparse
import csv
import io
import json
import math
import sqlite3
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

from pois_jakarta import JAKARTA_POIS
from rail_jakarta import (
    INTERMODAL_SKYBRIDGES,
    RAIL_LINES,
    RAIL_STATIONS,
    build_rail_trips,
)

GTFS_URL = "https://gtfs.transjakarta.co.id/files/file_gtfs.zip"
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_ZIP = DATA_DIR / "file_gtfs.zip"
DEFAULT_DB = DATA_DIR / "tj_offline.db"

KNOWN_BRT_SKYBRIDGES = [
    ("CSW 1", "ASEAN"),
    ("CSW 1", "Kejaksaan Agung"),
    ("CSW 1", "CSW 2"),
    ("ASEAN", "Kejaksaan Agung"),
    ("CSW 2", "ASEAN"),
    ("CSW 2", "Kejaksaan Agung"),
    ("Dukuh Atas", "Galunggung"),
    ("Kebayoran", "Velbak"),
]


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def parse_gtfs_time(s: str) -> int:
    """Parse HH:MM:SS into integer seconds; supports hours >= 24."""
    s = (s or "").strip()
    if not s:
        return 0
    parts = s.split(":")
    if len(parts) != 3:
        return 0
    try:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    except ValueError:
        return 0


def read_gtfs_csv(zf: zipfile.ZipFile, name: str) -> list[dict]:
    if name not in zf.namelist():
        return []
    with zf.open(name) as f:
        return list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")))


def download_gtfs(zip_path: Path, refresh: bool = False) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists() and not refresh:
        print(f"Using cached GTFS: {zip_path} ({zip_path.stat().st_size:,} bytes)")
        return
    print(f"Downloading {GTFS_URL} ...")
    req = urllib.request.Request(GTFS_URL, headers={"User-Agent": "tj-offline-poc/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    zip_path.write_bytes(data)
    print(f"Saved {zip_path} ({len(data):,} bytes)")


def build_database(zip_path: Path, db_path: Path) -> None:
    t0 = time.perf_counter()
    zf = zipfile.ZipFile(zip_path)

    raw_stops = read_gtfs_csv(zf, "stops.txt")
    raw_routes = read_gtfs_csv(zf, "routes.txt")
    raw_calendar = read_gtfs_csv(zf, "calendar.txt")
    raw_trips = read_gtfs_csv(zf, "trips.txt")
    raw_freqs = read_gtfs_csv(zf, "frequencies.txt")
    raw_stop_times = read_gtfs_csv(zf, "stop_times.txt")
    raw_transfers = read_gtfs_csv(zf, "transfers.txt")
    raw_fares = read_gtfs_csv(zf, "fare_attributes.txt")
    raw_fare_rules = read_gtfs_csv(zf, "fare_rules.txt")
    raw_shapes = read_gtfs_csv(zf, "shapes.txt")

    # --- 1. Canonical stop collapsing ---
    stop_by_id = {s["stop_id"]: s for s in raw_stops if s.get("stop_id")}
    canonical_of: dict[str, str] = {}
    for sid, s in stop_by_id.items():
        parent = (s.get("parent_station") or "").strip()
        if parent and parent in stop_by_id:
            canonical_of[sid] = parent
        else:
            canonical_of[sid] = sid

    # --- 2. Routes & fares ---
    fare_price: dict[str, int] = {}
    for f in raw_fares:
        fid = (f.get("fare_id") or "").strip()
        if fid:
            try:
                fare_price[fid] = int(float(f.get("price") or 0))
            except ValueError:
                fare_price[fid] = 0

    route_fare: dict[str, int] = {}
    for fr in raw_fare_rules:
        rid = (fr.get("route_id") or "").strip()
        fid = (fr.get("fare_id") or "").strip()
        if rid and fid in fare_price and rid not in route_fare:
            route_fare[rid] = fare_price[fid]

    routes: dict[str, dict] = {}
    for r in raw_routes:
        rid = (r.get("route_id") or "").strip()
        if not rid:
            continue
        desc = (r.get("route_desc") or "").strip()
        default_fare = 0 if "mikro" in desc.lower() or "wisata" in desc.lower() else 3500
        raw_col = (r.get("route_color") or "").strip().lstrip("#")
        color = f"#{raw_col.upper()}" if len(raw_col) == 6 else ("#00609C" if "mikro" in desc.lower() else "#38BDF8")
        routes[rid] = {
            "route_id": rid,
            "short_name": (r.get("route_short_name") or rid).strip(),
            "long_name": (r.get("route_long_name") or "").strip(),
            "route_desc": desc,
            "fare_idr": route_fare.get(rid, default_fare),
            "color": color,
        }

    # --- 3. Calendar ---
    calendar_rows = []
    for c in raw_calendar:
        sid = (c.get("service_id") or "").strip()
        if not sid:
            continue
        mask = 0
        for bit, col in enumerate(
            ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
        ):
            if (c.get(col) or "").strip() == "1":
                mask |= 1 << bit
        calendar_rows.append((sid, mask))

    # --- 4. Trips & Frequencies ---
    trips: dict[str, dict] = {}
    for t in raw_trips:
        tid = (t.get("trip_id") or "").strip()
        rid = (t.get("route_id") or "").strip()
        if not tid or rid not in routes:
            continue
        try:
            dir_id = int(t.get("direction_id") or 0)
        except (ValueError, TypeError):
            dir_id = 0
        trips[tid] = {
            "trip_id": tid,
            "route_id": rid,
            "service_id": (t.get("service_id") or "").strip(),
            "headsign": (t.get("trip_headsign") or "").strip(),
            "direction_id": dir_id,
            "shape_id": (t.get("shape_id") or "").strip(),
        }

    # --- 4b. Shapes (simplified road polylines for offline map rendering) ---
    by_shape: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    for row in raw_shapes:
        shid = (row.get("shape_id") or "").strip()
        if not shid:
            continue
        try:
            seq = int(row["shape_pt_sequence"])
            lat = float(row["shape_pt_lat"])
            lon = float(row["shape_pt_lon"])
        except (ValueError, KeyError, TypeError):
            continue
        by_shape[shid].append((seq, lat, lon))

    shape_rows: list[tuple[str, str]] = []
    for shid, pts in by_shape.items():
        pts.sort(key=lambda x: x[0])
        simplified: list[list[float]] = []
        last_lat, last_lon = None, None
        n_pts = len(pts)
        for idx, (_, lat, lon) in enumerate(pts):
            if idx == 0 or idx == n_pts - 1 or last_lat is None:
                simplified.append([round(lon, 5), round(lat, 5)])
                last_lat, last_lon = lat, lon
            else:
                # Keep point if >= 25 m from previous kept point
                if haversine_m(last_lat, last_lon, lat, lon) >= 25.0:
                    simplified.append([round(lon, 5), round(lat, 5)])
                    last_lat, last_lon = lat, lon
        if len(simplified) >= 2:
            shape_rows.append((shid, json.dumps(simplified, separators=(",", ":"))))

    freq_rows = []
    for fr in raw_freqs:
        tid = (fr.get("trip_id") or "").strip()
        if tid not in trips:
            continue
        s_sec = parse_gtfs_time(fr.get("start_time") or "")
        e_sec = parse_gtfs_time(fr.get("end_time") or "")
        if e_sec <= s_sec:
            continue
        try:
            hw = int(float(fr.get("headway_secs") or 600))
        except (ValueError, TypeError):
            hw = 600
        freq_rows.append((tid, s_sec, e_sec, max(60, hw)))

    # --- 5. Stop times (collapse to canonical stops, dedup adjacent, monotonic times) ---
    by_trip: dict[str, list[tuple[int, str, int, int]]] = defaultdict(list)
    for st in raw_stop_times:
        tid = (st.get("trip_id") or "").strip()
        raw_sid = (st.get("stop_id") or "").strip()
        if tid not in trips or raw_sid not in canonical_of:
            continue
        cid = canonical_of[raw_sid]
        try:
            seq = int(st.get("stop_sequence") or 0)
        except (ValueError, TypeError):
            continue
        arr = parse_gtfs_time(st.get("arrival_time") or "")
        dep = parse_gtfs_time(st.get("departure_time") or "") or arr
        by_trip[tid].append((seq, cid, arr, dep))

    trip_stop_rows = []
    active_cids: set[str] = set()
    brt_cids: set[str] = set()
    stop_routes: dict[str, set[str]] = defaultdict(set)

    for tid, items in by_trip.items():
        items.sort(key=lambda x: x[0])
        route = routes[trips[tid]["route_id"]]
        is_brt_route = route["route_desc"].upper() == "BRT"

        cleaned = []
        prev_cid = None
        prev_dep = -1
        for _, cid, arr, dep in items:
            if cid == prev_cid:
                continue
            if prev_dep >= 0:
                if arr < prev_dep:
                    arr = prev_dep + 120
                if dep < arr:
                    dep = arr + 10
            else:
                if dep < arr:
                    dep = arr + 10
            cleaned.append((cid, arr, dep))
            prev_cid = cid
            prev_dep = dep

        if len(cleaned) < 2:
            continue

        for idx, (cid, arr, dep) in enumerate(cleaned):
            trip_stop_rows.append((tid, idx, cid, arr, dep))
            active_cids.add(cid)
            if is_brt_route:
                brt_cids.add(cid)
            stop_routes[cid].add(route["short_name"])

    # Include official transfer endpoints in active_cids
    official_pairs: set[tuple[str, str]] = set()
    for tr in raw_transfers:
        fs = canonical_of.get((tr.get("from_stop_id") or "").strip())
        ts = canonical_of.get((tr.get("to_stop_id") or "").strip())
        if fs and ts and fs != ts and fs in stop_by_id and ts in stop_by_id:
            official_pairs.add((fs, ts))
            official_pairs.add((ts, fs))
            active_cids.add(fs)
            active_cids.add(ts)

    # --- 6. Build canonical stops list ---
    canonical_stops: dict[str, dict] = {}
    for cid in sorted(active_cids):
        s = stop_by_id[cid]
        try:
            lat = float(s["stop_lat"])
            lon = float(s["stop_lon"])
        except (ValueError, KeyError, TypeError):
            continue
        # Only true H* BRT haltes or stops actually served by a BRT corridor route are BRT haltes.
        # Non-BRT bus bays / terminals with location_type=1 (e.g. Blok M Jalur 2, Term. Pulo Gebang,
        # Transjakarta Tanah Abang 2, Transport Hub Dukuh Atas) are NOT paid BRT corridor haltes.
        is_brt = 1 if (cid.startswith("H") or cid in brt_cids) else 0
        # Sort route short names naturally (numeric first, then alpha)
        rlist = sorted(
            stop_routes.get(cid, set()),
            key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
        )
        canonical_stops[cid] = {
            "stop_id": cid,
            "name": (s.get("stop_name") or cid).strip(),
            "lat": lat,
            "lon": lon,
            "is_brt": is_brt,
            "mode": "tj",
            "served_routes_json": json.dumps(rlist, ensure_ascii=False),
        }

    # Add mode='tj' to all TransJakarta routes
    for r in routes.values():
        r["mode"] = "tj"

    # --- 6b. Merge Jabodetabek Rail (MRT Jakarta, LRT Jakarta, LRT Jabodebek, KRL, KA Bandara) ---
    rail_routes, rail_trips, rail_freqs, rail_stop_times, rail_shapes = build_rail_trips()
    rail_stop_routes: dict[str, set[str]] = defaultdict(set)
    for line in RAIL_LINES:
        for sid in line["stops"]:
            rail_stop_routes[sid].add(line["short_name"])

    for sid, st in RAIL_STATIONS.items():
        canonical_stops[sid] = {
            "stop_id": sid,
            "name": st["name"],
            "lat": float(st["lat"]),
            "lon": float(st["lon"]),
            "is_brt": 0,
            "mode": st["mode"],
            "served_routes_json": json.dumps(sorted(rail_stop_routes.get(sid, set())), ensure_ascii=False),
        }

    calendar_rows.append(("RAIL_DAILY", 127))
    for rr in rail_routes:
        base_fare = 3000 if rr["mode"] in ("mrt", "krl") else (5000 if rr["mode"] in ("lrt_j", "lrt_jb") else 70000)
        routes[rr["route_id"]] = {
            "route_id": rr["route_id"],
            "short_name": rr["short_name"],
            "long_name": rr["long_name"],
            "route_desc": rr["category"],
            "fare_idr": base_fare,
            "color": rr["color"],
            "mode": rr["mode"],
        }
    for rt in rail_trips:
        trips[rt["trip_id"]] = {
            "trip_id": rt["trip_id"],
            "route_id": rt["route_id"],
            "service_id": rt["service_id"],
            "headsign": rt["headsign"],
            "direction_id": rt["direction_id"],
            "shape_id": rt["shape_id"],
        }
    for rf in rail_freqs:
        freq_rows.append((rf["trip_id"], rf["start_sec"], rf["end_sec"], rf["headway_sec"]))
    for rst in rail_stop_times:
        trip_stop_rows.append((rst["trip_id"], rst["stop_seq"], rst["stop_id"], rst["offset_sec"], rst["offset_sec"]))
    for shid, coords in rail_shapes.items():
        shape_rows.append((shid, json.dumps(coords, separators=(",", ":"))))

    # Filter trip_stop_rows and official_pairs to valid coords
    trip_stop_rows = [r for r in trip_stop_rows if r[2] in canonical_stops]
    official_pairs = {
        (a, b) for (a, b) in official_pairs if a in canonical_stops and b in canonical_stops
    }

    # Add known integrated BRT skybridges missing from GTFS transfers.txt
    brt_by_name: dict[str, str] = {}
    for cid, s in canonical_stops.items():
        if s["is_brt"]:
            brt_by_name.setdefault(s["name"].strip().lower(), cid)
    for name_a, name_b in KNOWN_BRT_SKYBRIDGES:
        ca = brt_by_name.get(name_a.lower())
        cb = brt_by_name.get(name_b.lower())
        if ca and cb and ca != cb:
            official_pairs.add((ca, cb))
            official_pairs.add((cb, ca))

    # --- 7. Transfers: official + spatial grid proximity ---
    transfers: dict[tuple[str, str], tuple[int, int, int]] = {}  # (from, to) -> (walk_m, walk_sec, is_official)
    for a, b in official_pairs:
        sa, sb = canonical_stops[a], canonical_stops[b]
        dist = haversine_m(sa["lat"], sa["lon"], sb["lat"], sb["lon"])
        walk_m = int(round(dist)) if dist > 0 else 150
        walk_sec = max(120, int(round(walk_m / 1.1)))
        transfers[(a, b)] = (walk_m, walk_sec, 1)

    # Official rail-to-rail intermodal skybridge connectors (covered walkways, operator tap-out/in)
    for a, b, wm, ws in INTERMODAL_SKYBRIDGES:
        if a in canonical_stops and b in canonical_stops:
            transfers[(a, b)] = (wm, ws, 1)
            transfers[(b, a)] = (wm, ws, 1)

    # Known covered intermodal skybridges between Rail stations and TJ BRT haltes
    RAIL_BRT_SKYBRIDGES = [
        ("MRT_ASN", "ASEAN"),
        ("MRT_ASN", "CSW 1"),
        ("MRT_DKA", "Dukuh Atas"),
        ("MRT_DKA", "Galunggung"),
        ("LRTB_DKA", "Galunggung"),
        ("LRTB_DKA", "Dukuh Atas"),
        ("LRTB_CKK", "Cikoko"),
        ("KRL_CW", "Cikoko"),
        ("LRTJ_VLD", "Pemuda Rawamangun"),
        ("MRT_SNY", "Senayan Bank Jakarta"),
        ("MRT_BHI", "Bundaran HI ASTRA"),
        ("MRT_IST", "Polda Metro Jaya"),
        ("MRT_BNH", "Karet"),
        ("KRL_MRI", "Manggarai"),
        ("KRL_JUA", "Juanda"),
        ("KRL_JAKK", "Kota"),
    ]
    for rail_sid, brt_nm in RAIL_BRT_SKYBRIDGES:
        brt_cid = brt_by_name.get(brt_nm.lower())
        if rail_sid in canonical_stops and brt_cid:
            sa, sb = canonical_stops[rail_sid], canonical_stops[brt_cid]
            wm = max(60, int(round(haversine_m(sa["lat"], sa["lon"], sb["lat"], sb["lon"]))))
            ws = max(120, int(round(wm / 1.1)) + 60)
            transfers[(rail_sid, brt_cid)] = (wm, ws, 1)
            transfers[(brt_cid, rail_sid)] = (wm, ws, 1)

    cell_deg = 0.0055  # ~610m to cleanly connect rail stations to nearby bus stops
    grid: dict[tuple[int, int], list[str]] = defaultdict(list)
    for cid, s in canonical_stops.items():
        grid[(int(s["lat"] / cell_deg), int(s["lon"] / cell_deg))].append(cid)

    for a, sa in canonical_stops.items():
        cy = int(sa["lat"] / cell_deg)
        cx = int(sa["lon"] / cell_deg)
        a_is_rail = sa["mode"] != "tj"
        candidates = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                for b in grid.get((cy + dy, cx + dx), ()):
                    if b == a or (a, b) in transfers:
                        continue
                    sb = canonical_stops[b]
                    b_is_rail = sb["mode"] != "tj"
                    if a_is_rail or b_is_rail:
                        max_dist = 550.0
                    elif sa["is_brt"] and sb["is_brt"]:
                        max_dist = 350.0
                    else:
                        max_dist = 300.0
                    dist = haversine_m(sa["lat"], sa["lon"], sb["lat"], sb["lon"])
                    if dist <= max_dist:
                        # Prioritize rail & BRT neighbors, then closer distance
                        prio = 0 if (b_is_rail or sb["is_brt"]) else 1
                        candidates.append((prio, dist, b))
        candidates.sort()
        max_nb = 16 if a_is_rail else 12
        for _, dist, b in candidates[:max_nb]:
            walk_m = int(round(dist))
            walk_sec = max(60, int(round(walk_m / 1.15)) + 90)
            transfers[(a, b)] = (walk_m, walk_sec, 0)

    # --- 8. Write SQLite DB ---
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.executescript(
        """
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;

        CREATE TABLE stops (
            stop_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            lat REAL NOT NULL,
            lon REAL NOT NULL,
            is_brt INTEGER NOT NULL,
            mode TEXT NOT NULL,
            served_routes_json TEXT NOT NULL
        );

        CREATE TABLE routes (
            route_id TEXT PRIMARY KEY,
            short_name TEXT NOT NULL,
            long_name TEXT NOT NULL,
            route_desc TEXT NOT NULL,
            fare_idr INTEGER NOT NULL,
            color TEXT NOT NULL,
            mode TEXT NOT NULL
        );

        CREATE TABLE calendar (
            service_id TEXT PRIMARY KEY,
            days_mask INTEGER NOT NULL
        );

        CREATE TABLE trips (
            trip_id TEXT PRIMARY KEY,
            route_id TEXT NOT NULL,
            service_id TEXT NOT NULL,
            headsign TEXT NOT NULL,
            direction_id INTEGER NOT NULL,
            shape_id TEXT NOT NULL
        );

        CREATE TABLE shapes (
            shape_id TEXT PRIMARY KEY,
            coords_json TEXT NOT NULL
        );

        CREATE TABLE trip_frequencies (
            trip_id TEXT NOT NULL,
            start_sec INTEGER NOT NULL,
            end_sec INTEGER NOT NULL,
            headway_sec INTEGER NOT NULL
        );

        CREATE TABLE trip_stops (
            trip_id TEXT NOT NULL,
            seq INTEGER NOT NULL,
            stop_id TEXT NOT NULL,
            arr_sec INTEGER NOT NULL,
            dep_sec INTEGER NOT NULL
        );

        CREATE TABLE transfers (
            from_stop_id TEXT NOT NULL,
            to_stop_id TEXT NOT NULL,
            walk_m INTEGER NOT NULL,
            walk_sec INTEGER NOT NULL,
            is_official INTEGER NOT NULL,
            PRIMARY KEY (from_stop_id, to_stop_id)
        );

        CREATE TABLE pois (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            aliases_json TEXT NOT NULL,
            category TEXT NOT NULL,
            lat REAL NOT NULL,
            lon REAL NOT NULL,
            target_stop_name TEXT
        );

        CREATE TABLE meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )

    cur.executemany(
        "INSERT INTO stops VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (s["stop_id"], s["name"], s["lat"], s["lon"], s["is_brt"], s["mode"], s["served_routes_json"])
            for s in canonical_stops.values()
        ],
    )
    cur.executemany(
        "INSERT INTO routes VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (r["route_id"], r["short_name"], r["long_name"], r["route_desc"], r["fare_idr"], r["color"], r["mode"])
            for r in routes.values()
        ],
    )
    cur.executemany("INSERT INTO calendar VALUES (?, ?)", calendar_rows)
    cur.executemany(
        "INSERT INTO trips VALUES (?, ?, ?, ?, ?, ?)",
        [
            (t["trip_id"], t["route_id"], t["service_id"], t["headsign"], t["direction_id"], t["shape_id"])
            for t in trips.values()
        ],
    )
    cur.executemany("INSERT INTO shapes VALUES (?, ?)", shape_rows)
    cur.executemany("INSERT INTO trip_frequencies VALUES (?, ?, ?, ?)", freq_rows)
    cur.executemany("INSERT INTO trip_stops VALUES (?, ?, ?, ?, ?)", trip_stop_rows)
    cur.executemany(
        "INSERT INTO transfers VALUES (?, ?, ?, ?, ?)",
        [(a, b, wm, ws, off) for (a, b), (wm, ws, off) in transfers.items()],
    )
    cur.executemany(
        "INSERT INTO pois (name, aliases_json, category, lat, lon, target_stop_name) VALUES (?, ?, ?, ?, ?, ?)",
        [
            (
                p["name"],
                json.dumps(p.get("aliases", []), ensure_ascii=False),
                p.get("category", "landmark"),
                float(p["lat"]),
                float(p["lon"]),
                p.get("target_stop_name"),
            )
            for p in JAKARTA_POIS
        ],
    )

    # Indexes
    cur.executescript(
        """
        CREATE INDEX idx_trip_stops_trip ON trip_stops(trip_id, seq);
        CREATE INDEX idx_trip_stops_stop ON trip_stops(stop_id);
        CREATE INDEX idx_trip_freq_trip ON trip_frequencies(trip_id);
        CREATE INDEX idx_transfers_from ON transfers(from_stop_id);
        CREATE INDEX idx_stops_name ON stops(name);
        """
    )

    # Optional FTS5 search table
    fts_ok = False
    try:
        cur.execute(
            "CREATE VIRTUAL TABLE search_fts USING fts5(kind, ref_id, text)"
        )
        fts_rows = [
            ("stop", s["stop_id"], s["name"]) for s in canonical_stops.values()
        ]
        for idx, p in enumerate(JAKARTA_POIS, start=1):
            fts_rows.append(("poi", str(idx), " ".join([p["name"]] + p.get("aliases", []))))
        cur.executemany("INSERT INTO search_fts (kind, ref_id, text) VALUES (?, ?, ?)", fts_rows)
        fts_ok = True
    except sqlite3.OperationalError:
        pass

    meta = {
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_url": GTFS_URL,
        "stops_count": str(len(canonical_stops)),
        "brt_stops_count": str(sum(1 for s in canonical_stops.values() if s["is_brt"])),
        "rail_stops_count": str(sum(1 for s in canonical_stops.values() if s["mode"] != "tj")),
        "routes_count": str(len(routes)),
        "trips_count": str(len(trips)),
        "frequencies_count": str(len(freq_rows)),
        "trip_stops_count": str(len(trip_stop_rows)),
        "transfers_count": str(len(transfers)),
        "official_transfers_count": str(len(official_pairs)),
        "shapes_count": str(len(shape_rows)),
        "pois_count": str(len(JAKARTA_POIS)),
        "fts5": "1" if fts_ok else "0",
    }
    cur.executemany("INSERT INTO meta VALUES (?, ?)", list(meta.items()))

    conn.commit()
    conn.execute("VACUUM")
    conn.close()

    elapsed = time.perf_counter() - t0
    size_mb = db_path.stat().st_size / (1024 * 1024)
    print(f"Built {db_path} ({size_mb:.2f} MB) in {elapsed:.2f}s")
    for k, v in meta.items():
        if k not in ("built_at", "source_url"):
            print(f"  {k}: {v}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline TransJakarta SQLite DB from GTFS.")
    parser.add_argument("--refresh", action="store_true", help="Re-download file_gtfs.zip")
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP, help="Path to GTFS zip file")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="Output SQLite DB path")
    args = parser.parse_args()

    download_gtfs(args.zip, refresh=args.refresh)
    build_database(args.zip, args.db)


if __name__ == "__main__":
    main()
