#!/usr/bin/env python3
"""Offline TransJakarta place resolver and RAPTOR transit router."""

import argparse
import difflib
import json
import math
import re
import sqlite3
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from rail_jakarta import estimate_rail_leg_fare_idr

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB = BASE_DIR / "data" / "tj_offline.db"

DAY_NAMES = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
DAY_ALIASES = {
    "mon": 0, "monday": 0, "senin": 0,
    "tue": 1, "tuesday": 1, "selasa": 1,
    "wed": 2, "wednesday": 2, "rabu": 2,
    "thu": 3, "thursday": 3, "kamis": 3,
    "fri": 4, "friday": 4, "jumat": 4, "jum'at": 4,
    "sat": 5, "saturday": 5, "sabtu": 5,
    "sun": 6, "sunday": 6, "minggu": 6,
}

CATEGORY_PENALTY_SEC = {
    "MRT Jakarta": -60,
    "LRT Jakarta": 0,
    "LRT Jabodebek": 0,
    "KRL Commuter Line": 30,
    "BRT": 0,
    "Angkutan Umum Integrasi": 90,
    "Transjabodetabek": 120,
    "Rusun": 120,
    "Mikrotrans": 180,
    "KA Bandara": 900,
    "Royaltrans": 900,
    "Bus Wisata": 1200,
}

MODE_LABEL = {
    "mrt": "MRT",
    "lrt_j": "LRT Jakarta",
    "lrt_jb": "LRT Jabodebek",
    "krl": "KRL",
    "ka_bandara": "KA Bandara",
}


def stop_type_label(stop: dict) -> str:
    m = stop.get("mode", "tj")
    if m != "tj":
        return MODE_LABEL.get(m, m.upper())
    return "BRT" if stop.get("is_brt") else "non-BRT"

TRANSFER_PENALTY_SEC = 360  # 6-minute preference against extra transfers
MAX_WAIT_PEN_SEC = 900      # Cap average wait penalty at 15 min

# Stops/terminals where passengers must tap out & tap in again (never free in-station transfer
# and cannot stay onboard through a loop turnaround)
TAPOUT_TERMINAL_NAMES = {
    "blok m",
    "blok m jalur 2",
    "blok m jalur 3",
    "blok m jalur 4",
    "blok m jalur 5",
    "blok m jalur 6",
}

GENERIC_PREFIXES = (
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
)


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def normalize_text(text: str) -> str:
    s = (text or "").lower().strip()
    s = re.sub(r"[^\w\s.&-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_mode_pref(text: str) -> tuple[str, str | None]:
    """Extract optional explicit BRT / non-BRT qualifier and strip it from query."""
    s = (text or "").lower().strip()
    mode_pref: str | None = None
    # Handle trailing parenthetical tags like "(non brt)" or "(brt)"
    if re.search(r"\b(?:non[\s-]?brt|plang|pengumpan|feeder|mikrotrans|jaklingko)\b", s):
        mode_pref = "non_brt"
        s = re.sub(r"\b(?:non[\s-]?brt|plang|pengumpan|feeder|mikrotrans|jaklingko)\b", " ", s)
    elif re.search(r"\b(?:halte\s+brt|brt)\b", s):
        mode_pref = "brt"
        s = re.sub(r"\b(?:halte\s+brt|brt)\b", " ", s)
    s = re.sub(r"\(\s*\)", " ", s)
    return normalize_text(s), mode_pref


def walk_rank_cost(walk_m: int, walk_sec: int) -> float:
    """Apply pedestrian walk reluctance (2.4x) and extra discomfort beyond 600 m."""
    return float(walk_sec) * 2.4 + max(0, walk_m - 600) * 2.0


def strip_generic_prefix(norm: str) -> str:
    s = norm
    changed = True
    while changed:
        changed = False
        for p in GENERIC_PREFIXES:
            if s.startswith(p) and len(s) > len(p):
                s = s[len(p):].strip()
                changed = True
    return s


def fmt_hhmm(sec: int) -> str:
    h = (sec // 3600) % 24
    m = (sec % 3600) // 60
    return f"{h:02d}:{m:02d}"


def parse_time_str(time_str: str | None) -> tuple[int, str]:
    if not time_str:
        now = datetime.now()
        return now.hour * 3600 + now.minute * 60 + now.second, f"{now.hour:02d}:{now.minute:02d}"
    s = time_str.strip().lower().replace(".", ":")
    m = re.match(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$", s)
    if m:
        h, mi, se = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
        if 0 <= h <= 29 and 0 <= mi <= 59:
            return h * 3600 + mi * 60 + se, f"{h % 24:02d}:{mi:02d}"
    m2 = re.match(r"^(\d{1,2})$", s)
    if m2:
        h = int(m2.group(1))
        if 0 <= h <= 23:
            return h * 3600, f"{h:02d}:00"
    now = datetime.now()
    return now.hour * 3600 + now.minute * 60, f"{now.hour:02d}:{now.minute:02d}"


def parse_day(day: str | None) -> tuple[int, str]:
    if not day:
        idx = datetime.now().weekday()
        return 1 << idx, DAY_NAMES[idx]
    key = day.strip().lower()
    idx = DAY_ALIASES.get(key, datetime.now().weekday())
    return 1 << idx, DAY_NAMES[idx]


class TJRouter:
    def __init__(self, db_path: Path | str = DEFAULT_DB):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Database not found: {self.db_path}. Run `python3 build_db.py` first."
            )

        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row

        self.stops: dict[str, dict] = {}
        self.stops_by_norm_name: dict[str, list[str]] = defaultdict(list)
        self.stop_list: list[dict] = []
        for row in conn.execute("SELECT * FROM stops"):
            mode = row["mode"] if "mode" in row.keys() else "tj"
            d = {
                "stop_id": row["stop_id"],
                "name": row["name"],
                "norm": normalize_text(row["name"]),
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "is_brt": int(row["is_brt"]),
                "mode": mode,
                "routes": json.loads(row["served_routes_json"]),
            }
            self.stops[d["stop_id"]] = d
            self.stops_by_norm_name[d["norm"]].append(d["stop_id"])
            self.stop_list.append(d)

        self.routes: dict[str, dict] = {}
        self.routes_by_short: dict[str, list[str]] = defaultdict(list)
        for row in conn.execute("SELECT * FROM routes"):
            d = dict(row)
            d.setdefault("mode", "tj")
            self.routes[d["route_id"]] = d
            self.routes_by_short[d["short_name"].lower()].append(d["route_id"])

        self.calendar: dict[str, int] = {
            row["service_id"]: int(row["days_mask"])
            for row in conn.execute("SELECT service_id, days_mask FROM calendar")
        }

        self.trips: dict[str, dict] = {}
        for row in conn.execute("SELECT * FROM trips"):
            d = dict(row)
            self.trips[d["trip_id"]] = d

        self.shapes: dict[str, list[list[float]]] = {}
        try:
            for row in conn.execute("SELECT shape_id, coords_json FROM shapes"):
                self.shapes[row["shape_id"]] = json.loads(row["coords_json"])
        except sqlite3.OperationalError:
            pass

        self.trip_freqs: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
        for row in conn.execute(
            "SELECT trip_id, start_sec, end_sec, headway_sec FROM trip_frequencies"
        ):
            self.trip_freqs[row["trip_id"]].append(
                (int(row["start_sec"]), int(row["end_sec"]), int(row["headway_sec"]))
            )

        self.trip_stops: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
        self.stop_trips: dict[str, list[str]] = defaultdict(list)
        for row in conn.execute(
            "SELECT trip_id, seq, stop_id, arr_sec, dep_sec FROM trip_stops ORDER BY trip_id, seq"
        ):
            tid = row["trip_id"]
            sid = row["stop_id"]
            self.trip_stops[tid].append((sid, int(row["arr_sec"]), int(row["dep_sec"])))
            self.stop_trips[sid].append(tid)

        # Deduplicate stop_trips lists (in case of loop trips visiting a stop twice)
        for sid in list(self.stop_trips.keys()):
            self.stop_trips[sid] = list(dict.fromkeys(self.stop_trips[sid]))

        self.transfers: dict[str, list[tuple[str, int, int, int]]] = defaultdict(list)
        for row in conn.execute(
            "SELECT from_stop_id, to_stop_id, walk_m, walk_sec, is_official FROM transfers"
        ):
            self.transfers[row["from_stop_id"]].append(
                (
                    row["to_stop_id"],
                    int(row["walk_m"]),
                    int(row["walk_sec"]),
                    int(row["is_official"]),
                )
            )

        self.pois: list[dict] = []
        for row in conn.execute("SELECT * FROM pois"):
            aliases = json.loads(row["aliases_json"])
            self.pois.append(
                {
                    "id": row["id"],
                    "name": row["name"],
                    "norm": normalize_text(row["name"]),
                    "aliases": [normalize_text(a) for a in aliases],
                    "raw_aliases": aliases,
                    "category": row["category"],
                    "lat": float(row["lat"]),
                    "lon": float(row["lon"]),
                    "target_stop_name": row["target_stop_name"],
                }
            )

        conn.close()

    def _score_text_match(self, q: str, q_stripped: str, cand_norm: str) -> float:
        if not q or not cand_norm:
            return 0.0
        if q == cand_norm or q_stripped == cand_norm:
            return 1.0
        q_use = q_stripped or q
        q_tokens = set(q_use.split())
        c_tokens = set(cand_norm.split())
        if not q_tokens or not c_tokens:
            return 0.0

        # Whole-word containment
        if re.search(rf"(?:^|\s){re.escape(q_use)}(?:$|\s)", cand_norm):
            ratio_len = len(q_use) / max(len(cand_norm), 1)
            return min(0.89, 0.72 + 0.17 * ratio_len)
        if re.search(rf"(?:^|\s){re.escape(cand_norm)}(?:$|\s)", q_use):
            ratio_len = len(cand_norm) / max(len(q_use), 1)
            return min(0.87, 0.68 + 0.19 * ratio_len)

        # Substring fallback for longer tokens
        if len(q_use) >= 4 and q_use in cand_norm:
            return 0.66 + 0.14 * (len(q_use) / len(cand_norm))

        # Token Jaccard + SequenceMatcher
        inter = len(q_tokens & c_tokens)
        jaccard = inter / len(q_tokens | c_tokens)
        seq = difflib.SequenceMatcher(None, q_use, cand_norm).ratio()
        if inter > 0:
            return max(0.55 * seq + 0.45 * jaccard, seq * 0.92)
        return seq * 0.80

    def _nearest_stops_to_coord(
        self,
        lat: float,
        lon: float,
        max_brt_m: float = 1500.0,
        max_non_brt_m: float = 800.0,
        brt_limit: int = 5,
        non_brt_limit: int = 6,
        rail_limit: int = 5,
    ) -> list[dict]:
        brt_hits = []
        rail_hits = []
        other_hits = []
        for s in self.stop_list:
            # Fast bounding box reject (~0.03 deg ~ 3.3km)
            if abs(s["lat"] - lat) > 0.03 or abs(s["lon"] - lon) > 0.03:
                continue
            d = haversine_m(lat, lon, s["lat"], s["lon"])
            if s.get("mode", "tj") != "tj" and d <= max_brt_m:
                rail_hits.append((d, s))
            elif s["is_brt"] and d <= max_brt_m:
                brt_hits.append((d, s))
            elif not s["is_brt"] and d <= max_non_brt_m:
                other_hits.append((d, s))
        brt_hits.sort(key=lambda x: x[0])
        rail_hits.sort(key=lambda x: x[0])
        other_hits.sort(key=lambda x: x[0])

        out = []
        for d, s in rail_hits[:rail_limit]:
            out.append(self._seed_entry(s, d))
        for d, s in brt_hits[:brt_limit]:
            out.append(self._seed_entry(s, d))
        for d, s in other_hits[:non_brt_limit]:
            out.append(self._seed_entry(s, d))
        return out

    def _seed_entry(self, stop: dict, dist_m: float) -> dict:
        wm = int(round(dist_m))
        return {
            "stop_id": stop["stop_id"],
            "name": stop["name"],
            "is_brt": bool(stop["is_brt"]),
            "mode": stop.get("mode", "tj"),
            "walk_m": wm,
            "walk_sec": int(round(wm / 1.2)) if wm > 0 else 0,
            "lat": stop["lat"],
            "lon": stop["lon"],
            "routes": stop["routes"],
        }

    def _find_target_stop(self, name: str) -> dict | None:
        norm = normalize_text(name)
        sids = self.stops_by_norm_name.get(norm, [])
        if sids:
            # Prefer BRT stop if multiple
            sids_sorted = sorted(sids, key=lambda sid: (-self.stops[sid]["is_brt"], sid))
            return self.stops[sids_sorted[0]]
        # Substring fallback among BRT stops first
        best = None
        best_score = 0.0
        for s in self.stop_list:
            sc = self._score_text_match(norm, norm, s["norm"])
            if s["is_brt"]:
                sc += 0.05
            if sc > best_score:
                best_score = sc
                best = s
        return best if best_score >= 0.72 else None

    def _expand_stop_seeds(self, stop: dict, mode_pref: str | None = None) -> list[dict]:
        base_norm = stop["norm"]
        base_seed = self._seed_entry(stop, 0.0)
        base_seed["cross_mode_pen"] = 0.0
        seeds = {stop["stop_id"]: base_seed}

        candidates = []
        for s in self.stop_list:
            if s["stop_id"] == stop["stop_id"]:
                continue
            if abs(s["lat"] - stop["lat"]) > 0.007 or abs(s["lon"] - stop["lon"]) > 0.007:
                continue
            d = haversine_m(stop["lat"], stop["lon"], s["lat"], s["lon"])
            s_is_rail = s.get("mode", "tj") != "tj"
            max_d = 620.0 if (s_is_rail or stop.get("mode", "tj") != "tj") else (250.0 if s["is_brt"] else 200.0)
            if d <= max_d:
                sn = s["norm"]
                same_base = 0 if (sn == base_norm or sn.startswith(base_norm + " ") or base_norm.startswith(sn + " ")) else 1
                candidates.append((same_base, 0 if s_is_rail else 1, d, s))

        candidates.sort(key=lambda x: (x[0], x[1], x[2]))
        for _, _, d, s in candidates[:12]:
            entry = self._seed_entry(s, d)
            if stop["is_brt"] and not s["is_brt"] and s.get("mode", "tj") == "tj":
                # Exiting a BRT halte to a street non-BRT plang carries real friction
                entry["cross_mode_pen"] = 240.0
            elif s["is_brt"] != stop["is_brt"] or s.get("mode", "tj") != stop.get("mode", "tj"):
                entry["cross_mode_pen"] = 60.0
            else:
                entry["cross_mode_pen"] = 0.0
            seeds[s["stop_id"]] = entry

        return sorted(seeds.values(), key=lambda x: (x["walk_m"], not x["is_brt"]))

    def resolve_place(self, query: str) -> dict:
        q, mode_pref = extract_mode_pref(query)
        q_stripped = strip_generic_prefix(q)
        if not q:
            return {"status": "not_found", "query": query, "suggestions": []}

        scored: list[tuple[float, str, dict]] = []  # (score, kind, obj)

        # 1. POIs & aliases
        for p in self.pois:
            if mode_pref == "non_brt" and p["category"] == "halte_alias" and p.get("target_stop_name"):
                ts = self._find_target_stop(p["target_stop_name"])
                if ts and ts["is_brt"]:
                    continue
            best_p = self._score_text_match(q, q_stripped, p["norm"])
            for alias in p["aliases"]:
                a_sc = self._score_text_match(q, q_stripped, alias)
                if a_sc > best_p:
                    best_p = a_sc
            # Exact POI/alias gets top tie-break priority
            if best_p >= 0.999:
                if mode_pref == "non_brt" and p["category"] == "halte_alias":
                    continue
                best_p = 1.03 if p["category"] == "halte_alias" else 1.02
            if best_p >= 0.45:
                scored.append((best_p, "poi", p))

        has_exact_poi = any(sc >= 1.02 for sc, _, _ in scored)

        # 2. GTFS Stops (never skip stops when an explicit mode_pref is given, or when no exact POI exists)
        if mode_pref is not None or not has_exact_poi:
            exact_sids = self.stops_by_norm_name.get(q, []) or self.stops_by_norm_name.get(q_stripped, [])
            if exact_sids and mode_pref is None:
                for sid in exact_sids:
                    s = self.stops[sid]
                    scored.append((1.01 if s["is_brt"] else 0.995, "stop", s))
            else:
                q_use = q_stripped or q
                q_tokens = set(q_use.split())
                q_prefix = q_use[:2]
                for s in self.stop_list:
                    cn = s["norm"]
                    # Fast reject: require token overlap or substring match when mode_pref is set,
                    # otherwise also allow close length with shared 2-char prefix
                    if mode_pref is not None:
                        if q_use not in cn and not (q_tokens & set(cn.split())):
                            continue
                    elif q_prefix not in cn and not (q_tokens & set(cn.split())) and abs(len(cn) - len(q_use)) > 6:
                        continue
                    sc = self._score_text_match(q, q_stripped, cn)
                    if sc < 0.45:
                        continue
                    if mode_pref == "non_brt":
                        if s["is_brt"]:
                            sc -= 0.25
                        else:
                            sc += 0.08
                    elif mode_pref == "brt":
                        if s["is_brt"]:
                            sc += 0.12
                        else:
                            sc -= 0.20
                    else:
                        if sc >= 0.999:
                            sc = 1.01 if s["is_brt"] else 0.995
                        else:
                            if s["is_brt"]:
                                sc += 0.04
                            # Demote noisy roadside plang names unless explicitly matched
                            if (cn.startswith("sbr ") or " gg." in cn or " gg " in cn):
                                if "sbr" not in q and "gg" not in q:
                                    sc -= 0.08
                    if sc >= 0.45:
                        scored.append((sc, "stop", s))

        # Prefer exact/shorter stop names on ties (e.g., Mayestik 1 over Mayestik 2)
        scored.sort(key=lambda x: (-round(x[0], 6), x[2]["name"].lower()))
        if not scored or scored[0][0] < 0.55:
            suggestions = []
            seen = set()
            for _, kind, obj in scored[:12]:
                nm = obj["name"]
                if nm not in seen:
                    seen.add(nm)
                    suggestions.append(nm)
                if len(suggestions) >= 5:
                    break
            return {"status": "not_found", "query": query, "suggestions": suggestions}

        # Special ambiguity check for broad district names like "Kuningan":
        # If best score < 0.94 (not an exact stop/mall match) and distinct places >600m apart
        # score within 0.06 of best, ask user to clarify.
        top_score, top_kind, top_obj = scored[0]
        if top_score < 0.94 and mode_pref is None:
            distinct: list[dict] = [
                {"name": top_obj["name"], "kind": top_kind, "lat": top_obj["lat"], "lon": top_obj["lon"], "score": round(top_score, 3)}
            ]
            seen_names = {top_obj["name"].lower()}
            for sc, kind, obj in scored[1:40]:
                if sc < top_score - 0.06:
                    break
                if obj["name"].lower() in seen_names:
                    continue
                if all(haversine_m(obj["lat"], obj["lon"], d["lat"], d["lon"]) > 600.0 for d in distinct):
                    seen_names.add(obj["name"].lower())
                    distinct.append(
                        {"name": obj["name"], "kind": kind, "lat": obj["lat"], "lon": obj["lon"], "score": round(sc, 3)}
                    )
                if len(distinct) >= 5:
                    break
            if len(distinct) >= 2:
                return {
                    "status": "ambiguous",
                    "query": query,
                    "candidates": [d["name"] for d in distinct],
                }
        # Also catch exact broad district alias "kuningan" (many distinct haltes contain "kuningan")
        if mode_pref is None and (
            q_stripped == "kuningan" or (
                top_kind == "poi" and top_obj.get("category") == "district" and q_stripped == top_obj["norm"]
                and sum(1 for s in self.stop_list if s["is_brt"] and q_stripped in s["norm"]) >= 3
            )
        ):
            brt_matches = []
            seen_n = set()
            for s in self.stop_list:
                if s["is_brt"] and q_stripped in s["norm"] and s["name"] not in seen_n:
                    seen_n.add(s["name"])
                    brt_matches.append(s["name"])
            if len(brt_matches) >= 3:
                return {
                    "status": "ambiguous",
                    "query": query,
                    "candidates": sorted(brt_matches)[:6],
                }

        # Resolve winning object into seed stops
        warning = None
        if top_kind == "poi":
            target_name = top_obj.get("target_stop_name")
            if target_name:
                target_stop = self._find_target_stop(target_name)
                if target_stop:
                    seeds = self._expand_stop_seeds(target_stop, mode_pref=mode_pref)
                    return {
                        "status": "ok",
                        "query": query,
                        "matched_name": top_obj["name"],
                        "matched_kind": "halte_alias",
                        "matched_stop_id": target_stop["stop_id"],
                        "lat": target_stop["lat"],
                        "lon": target_stop["lon"],
                        "seeds": seeds,
                        "warning": None,
                    }
            seeds = self._nearest_stops_to_coord(top_obj["lat"], top_obj["lon"])
            if not seeds:
                seeds = self._nearest_stops_to_coord(
                    top_obj["lat"], top_obj["lon"], max_brt_m=3500.0, max_non_brt_m=2500.0
                )
                if seeds:
                    warning = f"No TransJakarta stop within 1.5 km of {top_obj['name']}; nearest is {seeds[0]['walk_m']} m away."
            if not seeds:
                return {
                    "status": "not_found",
                    "query": query,
                    "reason": f"No TransJakarta stops found near {top_obj['name']}.",
                    "suggestions": [],
                }
            return {
                "status": "ok",
                "query": query,
                "matched_name": top_obj["name"],
                "matched_kind": f"poi:{top_obj['category']}",
                "lat": top_obj["lat"],
                "lon": top_obj["lon"],
                "seeds": seeds,
                "warning": warning,
            }

        # Direct stop match
        seeds = self._expand_stop_seeds(top_obj, mode_pref=mode_pref)
        return {
            "status": "ok",
            "query": query,
            "matched_name": top_obj["name"],
            "matched_kind": "brt_stop" if top_obj["is_brt"] else "bus_stop",
            "matched_stop_id": top_obj["stop_id"],
            "lat": top_obj["lat"],
            "lon": top_obj["lon"],
            "seeds": seeds,
            "warning": None,
        }

    def nearest_stops(self, place: str, limit: int = 5) -> dict:
        res = self.resolve_place(place)
        if res["status"] != "ok":
            return res
        # Re-query wider set of nearby stops around resolved lat/lon for nice nearest listing
        lat, lon = res["lat"], res["lon"]
        nearby = []
        for s in self.stop_list:
            if abs(s["lat"] - lat) > 0.035 or abs(s["lon"] - lon) > 0.035:
                continue
            d = haversine_m(lat, lon, s["lat"], s["lon"])
            if d <= 2000.0:
                nearby.append((d, s))
        if not nearby:
            for s in self.stop_list:
                d = haversine_m(lat, lon, s["lat"], s["lon"])
                if d <= 4000.0:
                    nearby.append((d, s))
        # Ensure immediate siblings (<=150m, BRT or non-BRT) appear alongside the main halte
        nearby.sort(key=lambda x: (0 if x[0] <= 150 else (1 if (x[1]["is_brt"] and x[0] <= 1200) else 2), x[0]))
        # Deduplicate exact names keeping closest
        stops_out = []
        seen = set()
        for d, s in nearby:
            if s["name"] in seen:
                continue
            seen.add(s["name"])
            wm = int(round(d))
            stops_out.append(
                {
                    "stop_name": s["name"],
                    "is_brt": bool(s["is_brt"]),
                    "stop_type": stop_type_label(s),
                    "distance_m": wm,
                    "walk_min": max(1, round(wm / 72)) if wm > 30 else 0,
                    "lat": round(s["lat"], 5),
                    "lon": round(s["lon"], 5),
                    "routes": s["routes"][:12],
                }
            )
            if len(stops_out) >= limit:
                break
        return {
            "status": "ok",
            "place": res["matched_name"],
            "place_coord": [round(res["lon"], 5), round(res["lat"], 5)],
            "warning": res.get("warning"),
            "nearest_stops": stops_out,
        }

    def route_info(self, route_query: str) -> dict:
        q = normalize_text(route_query)
        q = re.sub(r"^(?:koridor|corridor|rute|route|bus|tj|busway)\s+", "", q).strip()
        q_nospace = q.replace(" ", "")
        rids = self.routes_by_short.get(q, []) or self.routes_by_short.get(q_nospace, [])
        if not rids:
            # Try exact route_id or fuzzy short_name
            for rid, r in self.routes.items():
                if rid.lower() == q or r["short_name"].lower().replace(".", "") == q.replace(".", ""):
                    rids.append(rid)
        if not rids:
            return {
                "status": "not_found",
                "query": route_query,
                "suggestions": sorted([r["short_name"] for r in self.routes.values()])[:10],
            }
        route = self.routes[rids[0]]
        rid = route["route_id"]
        route_trips = [t for t in self.trips.values() if t["route_id"] == rid]

        # Operating hours across all trips of this route
        min_start = 999999
        max_end = -1
        for t in route_trips:
            for s_sec, e_sec, _ in self.trip_freqs.get(t["trip_id"], []):
                if s_sec < min_start:
                    min_start = s_sec
                if e_sec > max_end:
                    max_end = e_sec
        if max_end < 0:
            hours = "Unknown"
        elif min_start == 0 and max_end >= 23 * 3600 + 50 * 60:
            hours = "24 hours (00:00 - 23:59)"
        else:
            hours = f"{fmt_hhmm(min_start)} - {fmt_hhmm(max_end)}"

        # Pick longest representative trip per direction_id (preferring main regular trips without 'via')
        directions = []
        for dir_id in (0, 1):
            candidates = [
                t for t in route_trips if t["direction_id"] == dir_id and t["trip_id"] in self.trip_stops
            ]
            if not candidates:
                continue
            # Prefer SH (daily) + longest trip that matches '-R' or isn't a tiny loop
            def trip_rank(t):
                ts = self.trip_stops[t["trip_id"]]
                is_daily = 1 if t["service_id"] == "SH" else 0
                is_loop = 1 if (ts and ts[0][0] == ts[-1][0]) else 0
                is_via = 1 if " via " in t["headsign"].lower() else 0
                return (is_daily, 1 - is_loop, 1 - is_via, len(ts))

            candidates.sort(key=trip_rank, reverse=True)
            best_t = candidates[0]
            stop_names = [self.stops[sid]["name"] for sid, _, _ in self.trip_stops[best_t["trip_id"]]]
            directions.append(
                {
                    "direction_id": dir_id,
                    "headsign": best_t["headsign"],
                    "num_stops": len(stop_names),
                    "stops": stop_names,
                    "_trip_id": best_t["trip_id"],
                }
            )

        return {
            "status": "ok",
            "route": route["short_name"],
            "name": route["long_name"],
            "category": route["route_desc"],
            "color": route.get("color", "#38BDF8"),
            "fare_idr": route["fare_idr"],
            "operating_hours": hours,
            "directions": directions,
        }

    def _active_trips_at(
        self,
        query_sec: int,
        day_bit: int,
        brt_only: bool,
        avoid_modes: set[str] | None = None,
        only_modes: set[str] | None = None,
        hard_avoid_routes: set[str] | None = None,
    ) -> dict[str, int]:
        """Return {trip_id: headway_sec} for trips active at query_sec and day_bit."""
        active: dict[str, int] = {}
        avoid_m = avoid_modes or set()
        hard_r = {x.lower() for x in (hard_avoid_routes or set())}
        for tid, t in self.trips.items():
            if tid not in self.trip_stops:
                continue
            mask = self.calendar.get(t["service_id"], 0)
            if (mask & day_bit) == 0:
                continue
            route = self.routes[t["route_id"]]
            rmode = route.get("mode", "tj")
            rdesc = route["route_desc"]
            if brt_only and rdesc.upper() != "BRT":
                continue
            if only_modes and rmode not in only_modes:
                continue
            if rmode in avoid_m:
                continue
            if "mikrotrans" in avoid_m and rdesc == "Mikrotrans":
                continue
            if route["short_name"].lower() in hard_r:
                continue
            best_hw = None
            for s_sec, e_sec, hw in self.trip_freqs.get(tid, []):
                if s_sec <= query_sec <= e_sec:
                    if best_hw is None or hw < best_hw:
                        best_hw = hw
            if best_hw is not None:
                active[tid] = best_hw
        return active

    def _run_raptor_pass(
        self,
        orig_seeds: dict[str, dict],
        dest_seeds: dict[str, dict],
        active_trips: dict[str, int],
        max_transfers: int,
        prefer_brt_backbone: bool = False,
        orig_matched_stop_id: str | None = None,
        dest_matched_stop_id: str | None = None,
        soft_avoid_routes: set[str] | None = None,
        preference: str = "balanced",
    ) -> list[tuple[float, dict]]:
        INF = 10**12
        max_legs = max_transfers + 1
        round_cost: list[dict[str, float]] = [{} for _ in range(max_legs + 1)]
        round_parent: list[dict[str, tuple]] = [{} for _ in range(max_legs + 1)]
        soft_av = {x.lower() for x in (soft_avoid_routes or set())}

        for sid, seed in orig_seeds.items():
            c_pen = float(seed.get("cross_mode_pen", 0.0))
            if prefer_brt_backbone and orig_matched_stop_id and sid != orig_matched_stop_id and not seed["is_brt"]:
                c_pen += 180.0
            round_cost[0][sid] = walk_rank_cost(seed["walk_m"], seed["walk_sec"]) + c_pen
            round_parent[0][sid] = ("origin", sid, seed["walk_m"], seed["walk_sec"])

        marked = set(orig_seeds.keys())
        dest_candidates: list[tuple[float, int, str]] = []

        for r in range(1, max_legs + 1):
            prev_cost = round_cost[r - 1]
            cur_cost: dict[str, float] = {}
            cur_parent: dict[str, tuple] = {}

            trips_to_scan: set[str] = set()
            for sid in marked:
                for tid in self.stop_trips.get(sid, ()):
                    if tid in active_trips:
                        trips_to_scan.add(tid)

            improved_by_ride: set[str] = set()

            for tid in trips_to_scan:
                t_info = self.trips[tid]
                route = self.routes[t_info["route_id"]]
                if prefer_brt_backbone and route.get("mode", "tj") != "tj":
                    # Pass 2 is strictly TransJakarta-only single-tap BRT backbone so users always
                    # see a pure Rp 3,500 TJ option alongside faster MRT/LRT/KRL intermodal options.
                    continue
                hw = active_trips[tid]
                wait_pen = min(hw / 2.0, MAX_WAIT_PEN_SEC)
                cat_pen = CATEGORY_PENALTY_SEC.get(route["route_desc"], 120)
                if prefer_brt_backbone and route["route_desc"] != "BRT":
                    # In Pass 2 (single-tap / BRT-integrated), allow buses that board or alight at a BRT halte
                    # (e.g. 4K into Kejaksaan Agung [BRT], T31 from ASEAN/Senayan [BRT]) without heavy penalty,
                    # while strongly penalizing pure street-to-street buses so single-tap integrated routes surface.
                    t_stop_ids = [s for s, _, _ in self.trip_stops[tid]]
                    touches_brt = any(self.stops[s]["is_brt"] for s in t_stop_ids)
                    reaches_dest = bool(set(t_stop_ids) & set(dest_seeds.keys()))
                    if not (touches_brt or reaches_dest):
                        cat_pen += 900
                    elif route["route_desc"] == "Mikrotrans":
                        cat_pen += 600
                t_pen = (TRANSFER_PENALTY_SEC * 3 if preference == "fewest_transfers" else TRANSFER_PENALTY_SEC) if r > 1 else 0
                avoid_pen = 1800 if (soft_av and route["short_name"].lower() in soft_av) else 0
                board_overhead = wait_pen + cat_pen + t_pen + avoid_pen

                t_stops = self.trip_stops[tid]
                best_board_cost = INF
                best_board_idx = -1
                best_board_dep = 0
                best_board_sid = ""

                for idx, (sid, arr_sec, dep_sec) in enumerate(t_stops):
                    if best_board_idx >= 0 and sid != best_board_sid:
                        ride_sec = max(0, arr_sec - best_board_dep)
                        arr_cost = best_board_cost + ride_sec
                        if arr_cost < cur_cost.get(sid, INF) and arr_cost < round_cost[r - 1].get(sid, INF):
                            cur_cost[sid] = arr_cost
                            cur_parent[sid] = (
                                "ride",
                                best_board_sid,
                                tid,
                                best_board_idx,
                                idx,
                                ride_sec,
                                hw,
                                r - 1,
                            )
                            improved_by_ride.add(sid)

                    # Passengers cannot remain onboard through a mandatory tap-out terminal turnaround
                    # (e.g., 6N-L01 looping through Blok M Jalur 2); reset boarding state after alighting here.
                    if best_board_idx >= 0 and self.stops[sid]["norm"] in TAPOUT_TERMINAL_NAMES:
                        best_board_cost = INF
                        best_board_idx = -1
                        best_board_dep = 0
                        best_board_sid = ""

                    if sid in prev_cost:
                        # Extra-tap / street-reboard penalty when transferring at a non-BRT street stop
                        # or a mandatory tap-out terminal (like Blok M). Same-station KRL/LRT transfers are free.
                        street_reboard_pen = 0.0
                        if r > 1:
                            prev_p = round_parent[r - 1].get(sid)
                            sid_mode = self.stops[sid].get("mode", "tj")
                            same_rail_gate = sid_mode in ("krl", "lrt_jb") and route.get("mode", "tj") == sid_mode
                            must_tapout = (
                                not same_rail_gate
                                and (
                                    not self.stops[sid]["is_brt"]
                                    or self.stops[sid]["norm"] in TAPOUT_TERMINAL_NAMES
                                    or route["route_desc"] == "Mikrotrans"
                                )
                            )
                            if prev_p and prev_p[0] == "ride" and must_tapout:
                                street_reboard_pen = 1800.0 if prefer_brt_backbone else 480.0
                        cand_board_cost = prev_cost[sid] + board_overhead + street_reboard_pen
                        if cand_board_cost < best_board_cost:
                            best_board_cost = cand_board_cost
                            best_board_idx = idx
                            best_board_dep = dep_sec
                            best_board_sid = sid

            for sid in improved_by_ride:
                if sid in dest_seeds:
                    ds = dest_seeds[sid]
                    total = cur_cost[sid] + walk_rank_cost(ds["walk_m"], ds["walk_sec"]) + float(ds.get("cross_mode_pen", 0.0))
                    dest_candidates.append((total, r, sid))

            round_cost[r] = dict(cur_cost)
            round_parent[r] = dict(cur_parent)

            next_marked = set(improved_by_ride)
            if r < max_legs:
                for sid in improved_by_ride:
                    base_c = cur_cost[sid]
                    for to_sid, walk_m, walk_sec, is_off in self.transfers.get(sid, ()):
                        if to_sid == sid:
                            continue
                        wc = base_c + walk_sec
                        # Realistic extra-tap & street-crossing penalty for non-skybridge street transfers
                        if not is_off:
                            wc += 1800 if prefer_brt_backbone else 480
                        if wc < round_cost[r].get(to_sid, INF) and wc < prev_cost.get(to_sid, INF):
                            round_cost[r][to_sid] = wc
                            round_parent[r][to_sid] = (
                                "walk",
                                sid,
                                walk_m,
                                walk_sec,
                                is_off,
                                r,
                            )
                            next_marked.add(to_sid)
                            if to_sid in dest_seeds:
                                ds = dest_seeds[to_sid]
                                total_w = wc + walk_rank_cost(ds["walk_m"], ds["walk_sec"]) + float(ds.get("cross_mode_pen", 0.0))
                                dest_candidates.append((total_w, r, to_sid))

            marked = next_marked
            if not marked:
                break

        dest_candidates.sort(key=lambda x: x[0])
        out: list[tuple[float, dict]] = []
        for total_cost, r_end, dest_sid in dest_candidates[:80]:
            journey = self._reconstruct(
                r_end,
                dest_sid,
                round_parent,
                orig_seeds,
                dest_seeds[dest_sid],
                orig_matched_stop_id=orig_matched_stop_id,
                dest_matched_stop_id=dest_matched_stop_id,
            )
            if not journey or not journey["legs"]:
                continue
            route_ids_seq = [leg["route"] for leg in journey["legs"]]
            if len(route_ids_seq) != len(set(route_ids_seq)):
                continue
            out.append((total_cost, journey))
        return out

    def _stitch_via_journey(self, j1: dict, j2: dict, via_name: str) -> dict:
        """Combine origin->via and via->destination journeys into one coherent multi-leg journey."""
        legs1 = list(j1["legs"])
        legs2 = list(j2["legs"])
        all_legs = legs1 + legs2
        tds = list(j1.get("transfers_detail", []))
        tws = list(j1.get("transfer_walks", []))
        offset = len(legs1)

        if legs1 and legs2:
            last1 = legs1[-1]
            first2 = legs2[0]
            s1 = self.stops.get(last1.get("_alight_sid", ""))
            s2 = self.stops.get(first2.get("_board_sid", ""))
            wm = int(round(haversine_m(s1["lat"], s1["lon"], s2["lat"], s2["lon"]))) if (s1 and s2) else 120
            wmin = max(1, round(wm / 72)) if wm > 15 else 0
            same_stop = last1.get("_alight_sid") == first2.get("_board_sid")
            m1, m2 = last1.get("mode", "tj"), first2.get("mode", "tj")
            if same_stop and m1 == m2 == "tj" and s1 and s1["is_brt"] and s1["norm"] not in TAPOUT_TERMINAL_NAMES:
                ttype, note = "in_station_brt", "stay inside halte, no tap-out"
            elif same_stop and m1 == m2 and m1 in ("krl", "lrt_jb"):
                ttype, note = "in_station_rail", "change platform inside station, no tap-out"
            elif same_stop:
                ttype, note = "same_stop_street", "tap out & tap in"
            else:
                ttype, note = "street_walk", "tap out & tap in"
            mid_td = {
                "after_leg": offset,
                "from_stop": last1["alight_stop"],
                "to_stop": first2["board_stop"],
                "from_stop_type": last1["alight_stop_type"],
                "to_stop_type": first2["board_stop_type"],
                "walk_m": wm,
                "walk_min": wmin,
                "is_skybridge": False,
                "transfer_type": ttype,
                "tap_note": note,
            }
            tds.append(mid_td)
            if wm > 15:
                tws.append(mid_td)
        for td in j2.get("transfers_detail", []):
            ntd = dict(td)
            ntd["after_leg"] = td["after_leg"] + offset
            tds.append(ntd)
        for tw in j2.get("transfer_walks", []):
            ntw = dict(tw)
            ntw["after_leg"] = tw["after_leg"] + offset
            tws.append(ntw)

        est_fare = j1["est_fare_idr"] + j2["est_fare_idr"]
        est_min = j1["est_total_min"] + j2["est_total_min"]
        notes = [n for n in (j1.get("fare_note"), j2.get("fare_note")) if n]
        notes.insert(0, f"Via {via_name}.")
        return {
            "option": 1,
            "transfers": max(0, len(all_legs) - 1),
            "est_total_min": est_min,
            "est_fare_idr": est_fare,
            "fare_note": " ".join(dict.fromkeys(notes)),
            "walk_start": j1.get("walk_start"),
            "legs": all_legs,
            "transfer_walks": tws,
            "transfers_detail": tds,
            "walk_end": j2.get("walk_end"),
        }

    def find_route(
        self,
        origin: str,
        destination: str,
        time_str: str | None = None,
        day: str | None = None,
        brt_only: bool = False,
        max_transfers: int = 3,
        avoid_routes: list[str] | None = None,
        hard_avoid_routes: list[str] | None = None,
        exclude_combos: list[tuple[str, ...]] | None = None,
        avoid_modes: list[str] | None = None,
        only_modes: list[str] | None = None,
        preference: str = "balanced",
        via: str | None = None,
    ) -> dict:
        t0 = time.perf_counter()

        # Optional waypoint ("via X" / "lewat X") routing: chain origin -> via -> destination
        if via:
            via_res = self.resolve_place(via)
            if via_res["status"] != "ok":
                return {"status": via_res["status"], "field": "via", "detail": via_res}
            r1 = self.find_route(
                origin, via, time_str=time_str, day=day, brt_only=brt_only,
                max_transfers=2, avoid_routes=avoid_routes, hard_avoid_routes=hard_avoid_routes,
                avoid_modes=avoid_modes, only_modes=only_modes, preference=preference,
            )
            if r1.get("status") != "ok" or not r1.get("options") or not r1["options"][0].get("legs"):
                return r1
            r2 = self.find_route(
                via, destination, time_str=time_str, day=day, brt_only=brt_only,
                max_transfers=2, avoid_routes=avoid_routes, hard_avoid_routes=hard_avoid_routes,
                avoid_modes=avoid_modes, only_modes=only_modes, preference=preference,
            )
            if r2.get("status") != "ok" or not r2.get("options") or not r2["options"][0].get("legs"):
                return r2
            stitched = []
            for j1 in r1["options"][:2]:
                for j2 in r2["options"][:2]:
                    stitched.append(self._stitch_via_journey(j1, j2, via_res["matched_name"]))
            stitched.sort(key=lambda j: (j["est_total_min"] + j["transfers"] * 6))
            chosen_via = stitched[:3]
            for i, opt in enumerate(chosen_via, start=1):
                opt["option"] = i
            return {
                "status": "ok",
                "origin": r1["origin"],
                "destination": r2["destination"],
                "origin_coord": r1.get("origin_coord"),
                "destination_coord": r2.get("destination_coord"),
                "query_time": r1["query_time"],
                "day": r1["day"],
                "brt_only": brt_only,
                "warning": f"Routed via {via_res['matched_name']}.",
                "options": chosen_via,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        orig_res = self.resolve_place(origin)
        if orig_res["status"] != "ok":
            return {"status": orig_res["status"], "field": "origin", "detail": orig_res}

        dest_res = self.resolve_place(destination)
        if dest_res["status"] != "ok":
            return {"status": dest_res["status"], "field": "destination", "detail": dest_res}

        query_sec, query_hhmm = parse_time_str(time_str)
        day_bit, day_name = parse_day(day)

        orig_seeds = {s["stop_id"]: s for s in orig_res["seeds"]}
        dest_seeds = {s["stop_id"]: s for s in dest_res["seeds"]}

        # Check if origin and destination overlap directly
        overlap = set(orig_seeds) & set(dest_seeds)
        if overlap:
            sname = self.stops[next(iter(overlap))]["name"]
            return {
                "status": "ok",
                "origin": orig_res["matched_name"],
                "destination": dest_res["matched_name"],
                "query_time": query_hhmm,
                "day": day_name,
                "options": [
                    {
                        "option": 1,
                        "transfers": 0,
                        "est_total_min": 5,
                        "est_fare_idr": 0,
                        "note": f"Origin and destination are right next to each other (around {sname}); you can walk directly.",
                        "legs": [],
                    }
                ],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        # Expand mode aliases (e.g. 'rail' -> all rail modes, 'lrt' -> lrt_j + lrt_jb)
        expanded_avoid_modes: set[str] = set()
        for m in (avoid_modes or []):
            ml = m.lower().strip()
            if ml == "rail":
                expanded_avoid_modes.update({"mrt", "lrt_j", "lrt_jb", "krl", "ka_bandara"})
            elif ml == "lrt":
                expanded_avoid_modes.update({"lrt_j", "lrt_jb"})
            else:
                expanded_avoid_modes.add(ml)
        expanded_only_modes: set[str] | None = None
        if only_modes:
            expanded_only_modes = set()
            for m in only_modes:
                ml = m.lower().strip()
                if ml == "rail":
                    expanded_only_modes.update({"mrt", "lrt_j", "lrt_jb", "krl", "ka_bandara"})
                elif ml == "lrt":
                    expanded_only_modes.update({"lrt_j", "lrt_jb"})
                else:
                    expanded_only_modes.add(ml)

        active_trips = self._active_trips_at(
            query_sec,
            day_bit,
            brt_only,
            avoid_modes=expanded_avoid_modes,
            only_modes=expanded_only_modes,
            hard_avoid_routes=set(hard_avoid_routes or []),
        )
        if not active_trips:
            return {
                "status": "no_route",
                "origin": orig_res["matched_name"],
                "destination": dest_res["matched_name"],
                "query_time": query_hhmm,
                "day": day_name,
                "reason": "No active transit trips found for the requested time/filter.",
            }

        orig_matched_sid = orig_res.get("matched_stop_id")
        dest_matched_sid = dest_res.get("matched_stop_id")
        soft_av = set(avoid_routes or [])
        eff_max_tr = max(max_transfers, 4) if preference == "alternative" else max_transfers

        all_cands = self._run_raptor_pass(
            orig_seeds,
            dest_seeds,
            active_trips,
            eff_max_tr,
            prefer_brt_backbone=False,
            orig_matched_stop_id=orig_matched_sid,
            dest_matched_stop_id=dest_matched_sid,
            soft_avoid_routes=soft_av,
            preference=preference,
        )
        # Fast second pass favoring single-tap BRT corridors + skybridges so BRT backbone
        # routes (like 4 -> Dukuh Atas -> 1 -> T31) are never pruned by street non-BRT buses
        if not brt_only and (not expanded_only_modes or "tj" in expanded_only_modes):
            all_cands.extend(
                self._run_raptor_pass(
                    orig_seeds,
                    dest_seeds,
                    active_trips,
                    eff_max_tr,
                    prefer_brt_backbone=True,
                    orig_matched_stop_id=orig_matched_sid,
                    dest_matched_stop_id=dest_matched_sid,
                    soft_avoid_routes=soft_av,
                    preference=preference,
                )
            )
        # If asking for alternatives with soft_avoid_routes, also run a pass with each individual
        # avoided route hard-removed (if it doesn't disconnect the network) to discover truly
        # distinct longer corridors!
        if soft_av and preference == "alternative":
            for av_r in list(soft_av)[:4]:
                sub_trips = {
                    tid: hw for tid, hw in active_trips.items()
                    if self.routes[self.trips[tid]["route_id"]]["short_name"].lower() != av_r.lower()
                }
                if sub_trips:
                    all_cands.extend(
                        self._run_raptor_pass(
                            orig_seeds,
                            dest_seeds,
                            sub_trips,
                            eff_max_tr,
                            prefer_brt_backbone=False,
                            orig_matched_stop_id=orig_matched_sid,
                            dest_matched_stop_id=dest_matched_sid,
                            soft_avoid_routes=soft_av,
                            preference=preference,
                        )
                    )

        if not all_cands:
            return {
                "status": "no_route",
                "origin": orig_res["matched_name"],
                "destination": dest_res["matched_name"],
                "query_time": query_hhmm,
                "day": day_name,
                "reason": "No route found within max transfers at this time/filter.",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        excl_combos = {tuple(x.lower() for x in c) for c in (exclude_combos or [])}
        soft_av_l = {x.lower() for x in soft_av}

        # Score each reconstructed journey uniformly across multi-modal & TJ passes
        def uniform_score(j: dict) -> float:
            uses_rail = any(lg.get("mode", "tj") != "tj" for lg in j["legs"])
            ws_m = (j.get("walk_start") or {}).get("walk_m", 0)
            we_m = (j.get("walk_end") or {}).get("walk_m", 0)
            long_walk_pen = (max(0, ws_m - 600) + max(0, we_m - 600)) * 0.025
            exit_brt_pen = 5.0 if (orig_matched_sid and self.stops[orig_matched_sid]["is_brt"] and j.get("walk_start") and j["walk_start"].get("to_stop_type") == "non-BRT") else 0.0
            overlap_pen = sum(25.0 for lg in j["legs"] if lg["route"].lower() in soft_av_l) if soft_av_l else 0.0
            if preference == "cheapest":
                return (
                    float(j["est_fare_idr"]) * 0.03
                    + float(j["est_total_min"]) * 0.5
                    + j["transfers"] * 6.0
                    + long_walk_pen
                )
            if preference == "fewest_transfers":
                return (
                    j["transfers"] * 60.0
                    + float(j["est_total_min"])
                    + (j["est_fare_idr"] / 3500.0) * 4.0
                    + long_walk_pen
                )
            if uses_rail:
                fare_pen = (j["est_fare_idr"] / 3500.0) * 3.0
            else:
                extra_taps = max(0, (j["est_fare_idr"] - 3500) // 3500)
                fare_pen = extra_taps * 22.0
            return (
                float(j["est_total_min"])
                + j["transfers"] * 6.0
                + fare_pen
                + long_walk_pen
                + exit_brt_pen
                + overlap_pen
            )

        options_by_sig: dict[tuple, tuple[float, dict]] = {}
        for _, journey in all_cands:
            sc = uniform_score(journey)
            sig = tuple(
                (leg["route"], leg["board_stop"], leg["alight_stop"])
                for leg in journey["legs"]
            )
            prev = options_by_sig.get(sig)
            if prev is None or sc < prev[0]:
                options_by_sig[sig] = (sc, journey)

        ranked = sorted(options_by_sig.values(), key=lambda x: x[0])

        # Relax time-gap & dominance cutoffs when user explicitly wants alternative / cheaper / fewest-transfer routes
        relax_cutoff = preference in ("alternative", "cheapest", "fewest_transfers") or bool(soft_av_l)
        max_time_slack = 120 if relax_cutoff else 25

        chosen: list[dict] = []
        used_route_combos: set[tuple[str, ...]] = set()
        for _, j in ranked:
            combo = tuple(leg["route"] for leg in j["legs"])
            combo_l = tuple(c.lower() for c in combo)
            if combo_l in excl_combos:
                continue
            if combo in used_route_combos and len(chosen) >= 1:
                continue
            # Drop only if strictly dominated on transfers, fare, AND time (unless exploring alternatives)
            if not relax_cutoff and any(
                c["transfers"] <= j["transfers"]
                and c["est_fare_idr"] <= j["est_fare_idr"]
                and c["est_total_min"] <= j["est_total_min"]
                and (c["transfers"] < j["transfers"] or c["est_fare_idr"] < j["est_fare_idr"] or c["est_total_min"] + 2 < j["est_total_min"])
                for c in chosen
            ):
                continue
            if chosen and j["est_total_min"] > chosen[0]["est_total_min"] + max_time_slack and j["transfers"] >= chosen[0]["transfers"] and j["est_fare_idr"] >= chosen[0]["est_fare_idr"]:
                continue
            if not relax_cutoff and j["transfers"] >= 3 and any(
                c["transfers"] <= 2 and c["est_fare_idr"] <= j["est_fare_idr"] and c["est_total_min"] <= j["est_total_min"] + 10
                for c in chosen
            ):
                continue
            used_route_combos.add(combo)
            chosen.append(j)
            if len(chosen) >= 3:
                break

        # Fallback if every candidate was in excl_combos (e.g. user cycled through all possible routes)
        if not chosen and ranked:
            for _, j in ranked[:3]:
                chosen.append(j)

        # If a 0-transfer option exists in ranked and wasn't included (normal mode), include it
        if not excl_combos and chosen and all(c["transfers"] > 0 for c in chosen):
            for _, j in ranked:
                if j["transfers"] == 0:
                    chosen.append(j)
                    break

        for i, opt in enumerate(chosen, start=1):
            opt["option"] = i

        warnings = [w for w in (orig_res.get("warning"), dest_res.get("warning")) if w]
        if preference == "cheapest":
            warnings.append("Sorted for cheapest fare (may take longer).")
        elif preference == "fewest_transfers":
            warnings.append("Sorted for fewest transfers (may take longer).")
        elif preference == "alternative" and excl_combos:
            warnings.append("Showing alternative routes different from previous options (may take longer).")
        return {
            "status": "ok",
            "origin": orig_res["matched_name"],
            "destination": dest_res["matched_name"],
            "origin_coord": [round(orig_res["lon"], 5), round(orig_res["lat"], 5)],
            "destination_coord": [round(dest_res["lon"], 5), round(dest_res["lat"], 5)],
            "query_time": query_hhmm,
            "day": day_name,
            "brt_only": brt_only,
            "warning": "; ".join(warnings) if warnings else None,
            "options": chosen,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def _reconstruct(
        self,
        r_end: int,
        dest_sid: str,
        round_parent: list[dict[str, tuple]],
        orig_seeds: dict[str, dict],
        dest_seed: dict,
        orig_matched_stop_id: str | None = None,
        dest_matched_stop_id: str | None = None,
    ) -> dict | None:
        steps = []
        cur_r = r_end
        cur_sid = dest_sid
        guard = 0
        while guard < 20:
            guard += 1
            p = round_parent[cur_r].get(cur_sid)
            if not p:
                return None
            kind = p[0]
            if kind == "origin":
                start_walk_m = p[2]
                start_walk_sec = p[3]
                start_stop_id = p[1]
                start_stop = self.stops[start_stop_id]["name"]
                start_stop_type = stop_type_label(self.stops[start_stop_id])
                break
            elif kind == "walk":
                _, prev_sid, walk_m, walk_sec, is_off, walk_r = p
                steps.append(
                    {
                        "type": "walk",
                        "from_sid": prev_sid,
                        "to_sid": cur_sid,
                        "from_stop": self.stops[prev_sid]["name"],
                        "to_stop": self.stops[cur_sid]["name"],
                        "from_stop_type": stop_type_label(self.stops[prev_sid]),
                        "to_stop_type": stop_type_label(self.stops[cur_sid]),
                        "walk_m": walk_m,
                        "walk_min": max(1, round(walk_sec / 60)),
                        "walk_sec": walk_sec,
                        "is_skybridge": bool(is_off),
                    }
                )
                cur_sid = prev_sid
                cur_r = walk_r
            elif kind == "ride":
                _, board_sid, tid, b_idx, a_idx, ride_sec, hw, prev_r = p
                t = self.trips[tid]
                route = self.routes[t["route_id"]]
                bs_obj = self.stops[board_sid]
                as_obj = self.stops[cur_sid]
                leg_dist_km = haversine_m(bs_obj["lat"], bs_obj["lon"], as_obj["lat"], as_obj["lon"]) * 1.15 / 1000.0
                steps.append(
                    {
                        "type": "ride",
                        "trip_id": tid,
                        "b_idx": b_idx,
                        "a_idx": a_idx,
                        "route": route["short_name"],
                        "route_name": route["long_name"],
                        "category": route["route_desc"],
                        "mode": route.get("mode", "tj"),
                        "color": route.get("color", "#38BDF8"),
                        "headsign": t["headsign"],
                        "board_sid": board_sid,
                        "alight_sid": cur_sid,
                        "board_stop": bs_obj["name"],
                        "alight_stop": as_obj["name"],
                        "board_stop_type": stop_type_label(bs_obj),
                        "alight_stop_type": stop_type_label(as_obj),
                        "num_stops": max(1, a_idx - b_idx),
                        "dist_km": leg_dist_km,
                        "est_ride_min": max(1, round(ride_sec / 60)),
                        "ride_sec": ride_sec,
                        "headway_min": max(1, round(hw / 60)),
                        "fare_idr": route["fare_idr"],
                    }
                )
                cur_sid = board_sid
                cur_r = prev_r
        else:
            return None

        steps.reverse()

        # Merge any trailing walk steps at the destination into walk_end (never drop silently!)
        extra_walk_m = 0
        extra_walk_sec = 0
        while steps and steps[-1]["type"] == "walk":
            tw = steps.pop()
            extra_walk_m += tw["walk_m"]
            extra_walk_sec += tw["walk_sec"]

        if not steps:
            return None

        final_ride = next((s for s in reversed(steps) if s["type"] == "ride"), None)
        if not final_ride:
            return None
        final_alight_sid = final_ride["alight_sid"]
        final_walk_m = dest_seed["walk_m"] + extra_walk_m
        final_walk_sec = dest_seed["walk_sec"] + extra_walk_sec

        legs = []
        leg_sids: list[tuple[str, str]] = []
        transfer_walks = []
        transfers_detail = []
        pending_walk: dict | None = None
        total_sec = start_walk_sec + final_walk_sec

        for st in steps:
            if st["type"] == "ride":
                if legs:
                    prev_leg = legs[-1]
                    prev_alight_sid = leg_sids[-1][1]
                    cur_board_sid = st["board_sid"]
                    prev_mode = prev_leg.get("mode", "tj")
                    cur_mode = st.get("mode", "tj")
                    is_mikro_pair = (
                        prev_leg["category"] == "Mikrotrans" or st["category"] == "Mikrotrans"
                    )
                    if pending_walk is not None:
                        if pending_walk["is_skybridge"] and prev_mode == "tj" and cur_mode == "tj" and not is_mikro_pair:
                            ttype = "skybridge_brt"
                            tap_note = "no tap-out"
                        elif pending_walk["is_skybridge"]:
                            ttype = "intermodal_skybridge"
                            tap_note = "tap out & tap in"
                        else:
                            ttype = "street_walk"
                            tap_note = "tap out & tap in"
                        tw_entry = {
                            "after_leg": len(legs),
                            "from_stop": pending_walk["from_stop"],
                            "to_stop": pending_walk["to_stop"],
                            "from_stop_type": pending_walk["from_stop_type"],
                            "to_stop_type": pending_walk["to_stop_type"],
                            "walk_m": pending_walk["walk_m"],
                            "walk_min": pending_walk["walk_min"],
                            "is_skybridge": pending_walk["is_skybridge"],
                            "transfer_type": ttype,
                            "tap_note": tap_note,
                        }
                        transfer_walks.append(tw_entry)
                        transfers_detail.append(tw_entry)
                        total_sec += pending_walk["walk_sec"]
                    else:
                        same_is_brt = bool(self.stops[cur_board_sid]["is_brt"])
                        is_tapout_term = self.stops[cur_board_sid]["norm"] in TAPOUT_TERMINAL_NAMES
                        if prev_mode == cur_mode and prev_mode in ("krl", "lrt_jb") and prev_alight_sid == cur_board_sid:
                            ttype = "in_station_rail"
                            tap_note = "change platform inside station, no tap-out"
                        elif prev_mode == "tj" and cur_mode == "tj" and same_is_brt and not is_tapout_term and not is_mikro_pair and prev_alight_sid == cur_board_sid:
                            ttype = "in_station_brt"
                            tap_note = "stay inside halte, no tap-out"
                        else:
                            ttype = "same_stop_street"
                            tap_note = "tap out & tap in again" if is_tapout_term else "re-board at same stop, tap card"
                        transfers_detail.append(
                            {
                                "after_leg": len(legs),
                                "from_stop": prev_leg["alight_stop"],
                                "to_stop": st["board_stop"],
                                "from_stop_type": prev_leg["alight_stop_type"],
                                "to_stop_type": st["board_stop_type"],
                                "walk_m": 0,
                                "walk_min": 0,
                                "is_skybridge": False,
                                "transfer_type": ttype,
                                "tap_note": tap_note,
                            }
                        )
                    pending_walk = None

                leg_out = {
                    "route": st["route"],
                    "route_name": st["route_name"],
                    "category": st["category"],
                    "mode": st.get("mode", "tj"),
                    "color": st["color"],
                    "headsign": st["headsign"],
                    "board_stop": st["board_stop"],
                    "alight_stop": st["alight_stop"],
                    "board_stop_type": st["board_stop_type"],
                    "alight_stop_type": st["alight_stop_type"],
                    "num_stops": st["num_stops"],
                    "dist_km": st.get("dist_km", 0.0),
                    "est_ride_min": st["est_ride_min"],
                    "headway_min": st["headway_min"],
                    "fare_idr": st["fare_idr"],
                    "_trip_id": st["trip_id"],
                    "_b_idx": st["b_idx"],
                    "_a_idx": st["a_idx"],
                    "_board_sid": st["board_sid"],
                    "_alight_sid": st["alight_sid"],
                }
                legs.append(leg_out)
                leg_sids.append((st["board_sid"], st["alight_sid"]))
                total_sec += st["ride_sec"] + min(st["headway_min"] * 30, 600)
            elif st["type"] == "walk" and legs:
                pending_walk = st

        if not legs:
            return None

        # Multi-modal fare estimate based on same-gate groups:
        # Stay free within in_station_brt, skybridge_brt, or in_station_rail (same KRL / LRT Jabodebek gate).
        tap_groups: list[list[dict]] = [[legs[0]]]
        for i in range(1, len(legs)):
            td = transfers_detail[i - 1]
            if td["transfer_type"] in ("in_station_brt", "skybridge_brt", "in_station_rail"):
                tap_groups[-1].append(legs[i])
            else:
                tap_groups.append([legs[i]])

        group_fares: list[tuple[str, int]] = []
        for grp in tap_groups:
            gmode = grp[0].get("mode", "tj")
            if gmode == "tj":
                gf = max(lg["fare_idr"] for lg in grp)
            else:
                tot_stops = sum(lg["num_stops"] for lg in grp)
                tot_km = sum(lg.get("dist_km", 0.0) for lg in grp)
                gf = estimate_rail_leg_fare_idr(gmode, tot_stops, tot_km)
            group_fares.append((gmode, gf))

        est_fare = sum(f for _, f in group_fares)
        paid_taps = sum(1 for _, f in group_fares if f > 0)
        modes_used = {lg.get("mode", "tj") for lg in legs}

        fare_notes: list[str] = []
        if modes_used == {"tj"} and est_fare >= 7000 and all(
            lg["category"] in ("BRT", "Angkutan Umum Integrasi", "Mikrotrans", "Transjabodetabek")
            for lg in legs
        ):
            fare_notes.append(
                f"Regular e-money ~Rp {est_fare:,} ({paid_taps} taps); Rp 3.500-5.000 with JakLingko integrated tariff (within 3h)."
            )
        elif len(modes_used & {"tj", "mrt", "lrt_j"}) >= 2:
            jl_sum = sum(f for m, f in group_fares if m in ("tj", "mrt", "lrt_j"))
            if jl_sum > 10000:
                fare_notes.append(
                    f"Regular e-money ~Rp {est_fare:,}; TJ+MRT/LRT Jakarta portion capped at Rp 10,000 via JakLingko integrated tariff (within 3h)."
                )
        if "ka_bandara" in modes_used:
            fare_notes.append("KA Bandara Soekarno-Hatta uses separate airport rail ticket (Rp 70,000).")
        if any(lg["category"] == "Mikrotrans" for lg in legs):
            fare_notes.append("Mikrotrans (JAK) Rp 0 (tap card required).")

        return {
            "transfers": len(legs) - 1,
            "est_total_min": max(1, round(total_sec / 60)),
            "est_fare_idr": est_fare,
            "fare_note": " ".join(fare_notes) if fare_notes else None,
            "walk_start": (
                {
                    "to_stop": start_stop,
                    "to_stop_type": start_stop_type,
                    "walk_m": start_walk_m,
                    "walk_min": max(1, round(start_walk_sec / 60)),
                }
                if (start_walk_m > 30 or (orig_matched_stop_id and start_stop_id != orig_matched_stop_id and start_walk_m > 0))
                else None
            ),
            "legs": legs,
            "transfer_walks": transfer_walks,
            "transfers_detail": transfers_detail,
            "walk_end": (
                {
                    "from_stop": self.stops[final_alight_sid]["name"],
                    "from_stop_type": stop_type_label(self.stops[final_alight_sid]),
                    "walk_m": final_walk_m,
                    "walk_min": max(1, round(final_walk_sec / 60)),
                }
                if (final_walk_m > 30 or (dest_matched_stop_id and final_alight_sid != dest_matched_stop_id and final_walk_m > 0))
                else None
            ),
        }


    def slice_trip_shape(self, trip_id: str, b_idx: int, a_idx: int) -> list[list[float]]:
        """Extract the exact road-following [lon, lat] polyline for a trip segment."""
        t_stops = self.trip_stops.get(trip_id, [])
        if not t_stops or b_idx < 0 or a_idx >= len(t_stops) or a_idx <= b_idx:
            return []
        stop_coords = [
            [round(self.stops[sid]["lon"], 5), round(self.stops[sid]["lat"], 5)]
            for sid, _, _ in t_stops[b_idx : a_idx + 1]
        ]
        t_info = self.trips.get(trip_id, {})
        shape = self.shapes.get(t_info.get("shape_id", ""))
        if not shape or len(shape) < 2:
            return stop_coords

        n_sh = len(shape)
        window = max(80, int(n_sh * 0.45))
        cursor = 0
        start_sh = 0
        end_sh = 0

        for k in range(a_idx + 1):
            sid = t_stops[k][0]
            slon = self.stops[sid]["lon"]
            slat = self.stops[sid]["lat"]
            hi = min(n_sh, cursor + window)
            best_j = cursor
            best_d2 = 1e9
            for j in range(cursor, hi):
                dx = shape[j][0] - slon
                dy = shape[j][1] - slat
                d2 = dx * dx + dy * dy
                if d2 < best_d2:
                    best_d2 = d2
                    best_j = j
            if best_d2 < 0.0002:  # ~1.5 km squared in deg
                cursor = best_j
            if k == b_idx:
                start_sh = cursor
            if k == a_idx:
                end_sh = cursor

        if end_sh > start_sh:
            seg = shape[start_sh : end_sh + 1]
            # Keep exact stop endpoints so lines meet pins cleanly
            return [stop_coords[0]] + seg + [stop_coords[-1]]
        return stop_coords

    def build_map_payload(self, tool_name: str, result: dict) -> dict | None:
        """Build GeoJSON-ready coordinates for offline MapLibre rendering (never sent to LLM)."""
        if not result or result.get("status") != "ok":
            return None

        if tool_name == "find_route":
            oc = result.get("origin_coord")
            dc = result.get("destination_coord")
            if not oc or not dc:
                return None
            opts_map = []
            for opt in result.get("options", [])[:3]:
                legs = opt.get("legs", [])
                legs_map = []
                walks_map = []
                markers = [
                    {
                        "kind": "origin",
                        "label": result["origin"],
                        "sublabel": "Start",
                        "lon": oc[0],
                        "lat": oc[1],
                    }
                ]

                if legs:
                    first_bs = self.stops.get(legs[0].get("_board_sid", ""))
                    if first_bs and (opt.get("walk_start") or haversine_m(oc[1], oc[0], first_bs["lat"], first_bs["lon"]) > 15):
                        ws = opt.get("walk_start") or {}
                        walks_map.append(
                            {
                                "kind": "start",
                                "label": f"Walk {ws.get('walk_m', int(haversine_m(oc[1], oc[0], first_bs['lat'], first_bs['lon'])))} m to {first_bs['name']}",
                                "coords": [oc, [round(first_bs["lon"], 5), round(first_bs["lat"], 5)]],
                            }
                        )

                    tds = {td["after_leg"]: td for td in opt.get("transfers_detail", [])}
                    for i, lg in enumerate(legs, start=1):
                        tid = lg.get("_trip_id", "")
                        coords = self.slice_trip_shape(tid, lg.get("_b_idx", 0), lg.get("_a_idx", 0))
                        bs = self.stops.get(lg.get("_board_sid", ""))
                        as_ = self.stops.get(lg.get("_alight_sid", ""))
                        legs_map.append(
                            {
                                "route": lg["route"],
                                "route_name": lg["route_name"],
                                "category": lg["category"],
                                "headsign": lg["headsign"],
                                "color": lg.get("color", "#38BDF8"),
                                "board_stop": lg["board_stop"],
                                "board_stop_type": lg.get("board_stop_type", ""),
                                "alight_stop": lg["alight_stop"],
                                "alight_stop_type": lg.get("alight_stop_type", ""),
                                "num_stops": lg["num_stops"],
                                "est_ride_min": lg["est_ride_min"],
                                "coords": coords,
                            }
                        )
                        if i == 1 and bs and haversine_m(oc[1], oc[0], bs["lat"], bs["lon"]) > 30:
                            markers.append(
                                {
                                    "kind": "board",
                                    "label": f"{bs['name']} [{lg.get('board_stop_type', '')}]",
                                    "sublabel": f"Board {lg['route']} (arah {lg['headsign']})",
                                    "lon": round(bs["lon"], 5),
                                    "lat": round(bs["lat"], 5),
                                }
                            )
                        if i in tds and as_:
                            td = tds[i]
                            next_lg = legs[i]
                            next_bs = self.stops.get(next_lg.get("_board_sid", ""))
                            markers.append(
                                {
                                    "kind": "transfer",
                                    "label": f"Transfer: {as_['name']} [{lg.get('alight_stop_type', '')}]",
                                    "sublabel": f"{lg['route']} → {next_lg['route']} ({td.get('tap_note', '')})",
                                    "lon": round(as_["lon"], 5),
                                    "lat": round(as_["lat"], 5),
                                }
                            )
                            if next_bs and next_bs["stop_id"] != as_["stop_id"]:
                                walks_map.append(
                                    {
                                        "kind": "skybridge" if td.get("transfer_type") == "skybridge_brt" else "street",
                                        "label": f"{'Skybridge' if td.get('transfer_type') == 'skybridge_brt' else 'Walk'} {td.get('walk_m', 0)} m ({td.get('tap_note', '')})",
                                        "coords": [
                                            [round(as_["lon"], 5), round(as_["lat"], 5)],
                                            [round(next_bs["lon"], 5), round(next_bs["lat"], 5)],
                                        ],
                                    }
                                )

                    last_as = self.stops.get(legs[-1].get("_alight_sid", ""))
                    if last_as and (opt.get("walk_end") or haversine_m(dc[1], dc[0], last_as["lat"], last_as["lon"]) > 15):
                        we = opt.get("walk_end") or {}
                        wm = we.get("walk_m", int(haversine_m(dc[1], dc[0], last_as["lat"], last_as["lon"])))
                        walks_map.append(
                            {
                                "kind": "end",
                                "label": f"Walk {wm} m from {last_as['name']} to {result['destination']}",
                                "coords": [[round(last_as["lon"], 5), round(last_as["lat"], 5)], dc],
                            }
                        )
                        if wm > 30:
                            markers.append(
                                {
                                    "kind": "alight",
                                    "label": f"{last_as['name']} [{legs[-1].get('alight_stop_type', '')}]",
                                    "sublabel": f"Alight from {legs[-1]['route']}",
                                    "lon": round(last_as["lon"], 5),
                                    "lat": round(last_as["lat"], 5),
                                }
                            )

                markers.append(
                    {
                        "kind": "destination",
                        "label": result["destination"],
                        "sublabel": "Destination",
                        "lon": dc[0],
                        "lat": dc[1],
                    }
                )
                opts_map.append(
                    {
                        "option": opt.get("option", len(opts_map) + 1),
                        "transfers": opt.get("transfers", 0),
                        "est_total_min": opt.get("est_total_min"),
                        "est_fare_idr": opt.get("est_fare_idr"),
                        "fare_note": opt.get("fare_note"),
                        "legs": legs_map,
                        "walks": walks_map,
                        "markers": markers,
                    }
                )
            return {
                "type": "route",
                "origin": {"name": result["origin"], "lon": oc[0], "lat": oc[1]},
                "destination": {"name": result["destination"], "lon": dc[0], "lat": dc[1]},
                "options": opts_map,
            }

        if tool_name == "nearest_stops":
            pc = result.get("place_coord")
            if not pc:
                return None
            return {
                "type": "nearest",
                "center": {"name": result["place"], "lon": pc[0], "lat": pc[1]},
                "stops": [
                    {
                        "name": s["stop_name"],
                        "stop_type": s.get("stop_type", "BRT" if s.get("is_brt") else "non-BRT"),
                        "distance_m": s["distance_m"],
                        "walk_min": s["walk_min"],
                        "routes": s["routes"][:8],
                        "lon": s["lon"],
                        "lat": s["lat"],
                    }
                    for s in result.get("nearest_stops", [])
                    if "lat" in s and "lon" in s
                ],
            }

        if tool_name == "route_info":
            dirs_map = []
            for d in result.get("directions", [])[:2]:
                tid = d.get("_trip_id")
                t_stops = self.trip_stops.get(tid, []) if tid else []
                if not t_stops:
                    continue
                coords = self.slice_trip_shape(tid, 0, len(t_stops) - 1)
                stops_pts = [
                    {
                        "name": self.stops[sid]["name"],
                        "stop_type": "BRT" if self.stops[sid]["is_brt"] else "non-BRT",
                        "lon": round(self.stops[sid]["lon"], 5),
                        "lat": round(self.stops[sid]["lat"], 5),
                    }
                    for sid, _, _ in t_stops
                ]
                dirs_map.append({"headsign": d["headsign"], "coords": coords, "stops": stops_pts})
            return {
                "type": "route_info",
                "route": result["route"],
                "name": result["name"],
                "color": result.get("color", "#38BDF8"),
                "directions": dirs_map,
            }

        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline TransJakarta GTFS Router CLI")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_route = sub.add_parser("route", help="Find route between two places/stops")
    p_route.add_argument("origin")
    p_route.add_argument("destination")
    p_route.add_argument("--time", dest="time_str", default=None)
    p_route.add_argument("--day", default=None)
    p_route.add_argument("--brt-only", action="store_true")

    p_near = sub.add_parser("nearest", help="Find nearest TransJakarta stops to a place")
    p_near.add_argument("place")
    p_near.add_argument("--limit", type=int, default=5)

    p_info = sub.add_parser("info", help="Show info & stops for a TransJakarta route")
    p_info.add_argument("route")

    args = parser.parse_args()
    router = TJRouter(args.db)
    if args.cmd == "route":
        res = router.find_route(
            args.origin, args.destination, time_str=args.time_str, day=args.day, brt_only=args.brt_only
        )
    elif args.cmd == "nearest":
        res = router.nearest_stops(args.place, limit=args.limit)
    else:
        res = router.route_info(args.route)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
