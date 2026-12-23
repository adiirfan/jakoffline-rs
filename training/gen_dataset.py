#!/usr/bin/env python3
"""Generate a grounded synthetic tool-calling dataset for fine-tuning Qwen3.5-0.8B
on the hybrid offline TransJakarta assistant.

Every tool response comes directly from TJRouter (data/tj_offline.db) formatted with
format_tool_for_llm(). Exact (origin, destination) pairs and evaluation subjects from
test_poc.py / stress_test.py / eval_finetune.py are strictly excluded.
"""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from assistant import SYSTEM_PROMPT, format_tool_for_llm
from pois_jakarta import JAKARTA_POIS
from router import DEFAULT_DB, TJRouter, haversine_m

OUT_DIR = Path(__file__).resolve().parent / "finetune"

# Normalized exact pairs excluded from BOTH train and val (used in E2E eval suites)
EXCLUDED_ROUTE_PAIRS = {
    ("grand indonesia", "blok m square"),
    ("gi", "blok m square"),
    ("gi", "cp"),
    ("grand indonesia", "central park"),
    ("kota tua", "ragunan"),
    ("blok m", "grogol"),
    ("bundaran hi", "blok m"),
    ("pluit 1", "mayestik"),
    ("pluit", "mayestik"),
    ("pluit 1", "mayestik 1"),
    ("pluit", "pik"),
    ("pluit 1", "pik"),
    ("aeon mall", "binus anggrek"),
    ("aeon mall jgc", "binus anggrek"),
    ("stasiun kcic halim", "blok m"),
    ("kcic halim", "blok m"),
    ("mayestik", "blok m"),
    ("mayestik 1", "blok m"),
    ("pluit 1", "ragunan"),
    ("binus anggrek", "blok m"),
}

EXCLUDED_NEAREST = {"scbd", "mayestik", "gambir", "stasiun gambir"}
EXCLUDED_ROUTE_INFO = {"6b"}
EXCLUDED_AMBIGUOUS = {"kuningan"}

UNKNOWN_PLACES = [
    "Bandung", "Surabaya", "Yogyakarta", "Semarang", "Bali", "Medan", "Makassar",
    "Stasiun Mars 99", "Atlantis Wakanda", "Mall Konoha", "Halte Bikini Bottom",
    "Changi Airport", "Tokyo Station", "Sentral KL", "Bukit Bintang",
    "Pantai Kuta", "Malioboro", "Gedung Sate", "Braga Street",
    "Bekasi Barat Plaza XYZ", "Depok Town Center 999", "Bogor Botanical XYZ",
]

ID_TIME_PHRASINGS = [
    ("jam 6 pagi", "06:00"),
    ("jam 7 pagi", "07:00"),
    ("jam setengah 8 pagi", "07:30"),
    ("jam 9 pagi", "09:00"),
    ("jam 12 siang", "12:00"),
    ("jam 3 sore", "15:00"),
    ("jam 5 sore", "17:00"),
    ("jam setengah 7 malem", "18:30"),
    ("jam 8 malem", "20:00"),
    ("jam 9 malam", "21:00"),
    ("jam 10 malem", "22:00"),
    ("jam setengah 11 malem", "22:30"),
    ("jam 11 malem", "23:00"),
    ("jam 11 malam", "23:00"),
    ("jam setengah 12 malem", "23:30"),
    ("jam 23:15", "23:15"),
    ("jam 23:45", "23:45"),
    ("jam 05:30", "05:30"),
]

EN_TIME_PHRASINGS = [
    ("at 6am", "06:00"),
    ("at 7:30 am", "07:30"),
    ("at 9:00", "09:00"),
    ("at 1pm", "13:00"),
    ("at 5pm", "17:00"),
    ("at 8:30pm", "20:30"),
    ("at 10pm", "22:00"),
    ("at 10:30pm", "22:30"),
    ("at 11pm", "23:00"),
    ("at 11:30pm", "23:30"),
    ("at 23:15", "23:15"),
    ("at 23:45", "23:45"),
]

ID_ROUTE_TEMPLATES = [
    "gw nyasar di deket {o}, mau ke {d} naik tj apa?",
    "dari {o} ke {d} naik transjakarta gimana ya?",
    "mau ke {d} dari {o}, naik busway apa bg?",
    "dr {o} ke {d} naik apa dong",
    "gmn cara ke {d} dr {o} pake tj?",
    "aku di {o} mau menuju {d}, rutenya apa?",
    "Bagaimana cara menuju {d} dari {o} naik TransJakarta?",
    "bro dari {o} ke {d} naik koridor berapa?",
    "dari {o} mw ke {d} naik tj/jaklingko apa ya",
    "dari {o} ke {d} naik MRT/LRT/KRL atau TJ apa?",
    "tolong kasih rute tj dari {o} ke {d}",
    "posisi di {o}, tujuan {d}. naik transportasi umum apa?",
    "kalo dari {o} ke {d} naik busway atau kereta apa?",
]

EN_ROUTE_TEMPLATES = [
    "How do I get from {o} to {d} using TransJakarta?",
    "How do I get from {o} to {d} by public transit (TJ/MRT/LRT/KRL)?",
    "I'm at {o}, what bus or train should I take to {d}?",
    "Route from {o} to {d} by TJ/MRT/KRL please",
    "What's the best transit route from {o} to {d}?",
    "I'm near {o} and need to go to {d}",
    "From {o} to {d} via busway/TransJakarta?",
    "Guide me from {o} to {d} using public bus",
]


def norm_pair(a: str, b: str) -> tuple[str, str]:
    return (re.sub(r"\s+", " ", a.lower().strip()), re.sub(r"\s+", " ", b.lower().strip()))


def is_excluded_pair(a: str, b: str) -> bool:
    na, nb = norm_pair(a, b)
    if (na, nb) in EXCLUDED_ROUTE_PAIRS or (nb, na) in EXCLUDED_ROUTE_PAIRS:
        return True
    # Also guard core alias variations against Pluit/Mayestik/GI/AEON/KCIC
    strip = lambda s: re.sub(r"\b(halte|stasiun|non[\s-]?brt|brt|jgc)\b", "", s).strip()
    sa, sb = re.sub(r"\s+", " ", strip(na)), re.sub(r"\s+", " ", strip(nb))
    if (sa, sb) in EXCLUDED_ROUTE_PAIRS or (sb, sa) in EXCLUDED_ROUTE_PAIRS:
        return True
    return False


def format_route_reply_id(llm_view: dict, rng: random.Random) -> str:
    opts = llm_view.get("options", [])
    orig, dest, qt = llm_view["origin"], llm_view["destination"], llm_view["query_time"]
    if not opts:
        return f"Maaf, belum ada opsi rute dari {orig} ke {dest} pukul {qt} WIB."
    # Check walkable same-spot
    if len(opts) == 1 and not opts[0].get("steps"):
        return f"{orig} dan {dest} letaknya sangat dekat, kamu bisa langsung jalan kaki sekitar {opts[0].get('total_time_min', 5)} menit."

    headers = [
        f"Dari {orig} ke {dest} (pukul {qt} WIB):",
        f"Rute TransJakarta dari {orig} ke {dest} ({qt} WIB):",
        f"Ini panduan dari {orig} ke {dest} jam {qt} WIB:",
    ]
    lines = [rng.choice(headers)]
    if llm_view.get("warning"):
        lines.append(f"Catatan: {llm_view['warning']}")

    for opt in opts:
        tr = opt["transfers"]
        tr_lbl = "tanpa transit" if tr == 0 else f"{tr}x transit"
        fare_str = f"Rp {opt['fare_rp']:,}".replace(",", ".")
        if len(opts) > 1:
            lines.append(f"\n**Opsi {opt['option']}** (~{opt['total_time_min']} menit, {tr_lbl}, {fare_str}):")
        else:
            lines.append(f"Estimasi: ~{opt['total_time_min']} menit, {tr_lbl}, tarif {fare_str}.")
        for idx, step in enumerate(opt["steps"], start=1):
            lines.append(f"{idx}. {translate_step_id(step)}")
        if opt.get("fare_note"):
            lines.append(f"Info tarif: {opt['fare_note']}")
    return "\n".join(lines)


def format_route_reply_en(llm_view: dict, rng: random.Random) -> str:
    opts = llm_view.get("options", [])
    orig, dest, qt = llm_view["origin"], llm_view["destination"], llm_view["query_time"]
    if not opts:
        return f"Sorry, no active route found from {orig} to {dest} at {qt} WIB."
    if len(opts) == 1 and not opts[0].get("steps"):
        return f"{orig} and {dest} are right next to each other; you can walk directly (~{opts[0].get('total_time_min', 5)} min)."

    headers = [
        f"From {orig} to {dest} (at {qt} WIB):",
        f"Here is how to go from {orig} to {dest} ({qt} WIB):",
        f"TransJakarta route from {orig} to {dest} ({qt} WIB):",
    ]
    lines = [rng.choice(headers)]
    if llm_view.get("warning"):
        lines.append(f"Note: {llm_view['warning']}")
    for opt in opts:
        tr = opt["transfers"]
        tr_lbl = "direct" if tr == 0 else f"{tr} transfer{'s' if tr > 1 else ''}"
        fare_str = f"Rp {opt['fare_rp']:,}"
        if len(opts) > 1:
            lines.append(f"\n**Option {opt['option']}** (~{opt['total_time_min']} min, {tr_lbl}, {fare_str}):")
        else:
            lines.append(f"Est. ~{opt['total_time_min']} min, {tr_lbl}, fare {fare_str}.")
        for idx, step in enumerate(opt["steps"], start=1):
            lines.append(f"{idx}. {step}")
        if opt.get("fare_note"):
            lines.append(f"Fare note: {opt['fare_note']}")
    return "\n".join(lines)


def translate_step_id(step: str) -> str:
    """Clean, accurate Indonesian rendering of a deterministic English step string."""
    s = step
    if s.startswith("Walk "):
        m = re.match(r"Walk (\d+ m \(\d+ min\)) to (.+)", s)
        if m:
            return f"Jalan kaki {m.group(1).replace('min', 'menit')} ke {m.group(2)}."
        m2 = re.match(r"Walk (\d+ m \(\d+ min\)) from (.+) to (.+)", s)
        if m2:
            return f"Jalan kaki {m2.group(1).replace('min', 'menit')} dari {m2.group(2)} ke {m2.group(3)}."
    if s.startswith("Take "):
        m = re.match(
            r"Take (.+?) from (.+?) to (.+?) \((\d+) stops?, ~(\d+) min\)", s
        )
        if m:
            return f"Naik {m.group(1)} dari {m.group(2)}, turun di {m.group(3)} ({m.group(4)} pemberhentian, ~{m.group(5)} menit)."
    if s.startswith("Transfer inside "):
        m_rail = re.match(r"Transfer inside (.+) station \(change platform, no tap-out\)", s)
        if m_rail:
            return f"Transit di dalam stasiun {m_rail.group(1)} (pindah peron, tanpa tap out)."
        m = re.match(r"Transfer inside (.+) halte \(no tap-out\)", s)
        if m:
            return f"Transit di dalam halte {m.group(1)} (tanpa tap out)."
    if s.startswith("Transfer via skybridge "):
        m_im = re.match(r"Transfer via skybridge (\d+ m) \((\d+) min, tap out & tap in\) from (.+) to (.+)", s)
        if m_im:
            return f"Transit lewat skybridge {m_im.group(1)} (~{m_im.group(2)} menit, tap out lalu tap in) dari {m_im.group(3)} ke {m_im.group(4)}."
        m = re.match(r"Transfer via skybridge (\d+ m) \((\d+) min, no tap-out\) from (.+) to (.+)", s)
        if m:
            return f"Transit lewat skybridge {m.group(1)} (~{m.group(2)} menit, tanpa tap out) dari {m.group(3)} ke {m.group(4)}."
    if s.startswith("Transfer at "):
        m = re.match(r"Transfer at (.+) \((.+)\)", s)
        if m:
            return f"Transit di {m.group(1)} ({m.group(2)})."
    if s.startswith("Re-board at "):
        m = re.match(r"Re-board at (.+) \(tap card\)", s)
        if m:
            return f"Naik lagi di {m.group(1)} (tap kartu)."
    if s.startswith("Exit & walk "):
        m = re.match(r"Exit & walk (\d+ m) \((\d+) min, tap out & tap in\) from (.+) to (.+)", s)
        if m:
            return f"Keluar & jalan {m.group(1)} (~{m.group(2)} menit, tap out lalu tap in) dari {m.group(3)} ke {m.group(4)}."
    return s


def format_no_route_reply(llm_view: dict, lang: str) -> str:
    o, d, qt = llm_view.get("origin"), llm_view.get("destination"), llm_view.get("query_time")
    if lang == "en":
        return (
            f"Sorry, there is no active TransJakarta route from {o} to {d} at {qt} WIB. "
            "Many Non-BRT, Mikrotrans (JAK), and shuttle routes (like 7W) only operate around 05:00-22:00. "
            "Try checking during daytime hours or a nearby 24-hour BRT corridor."
        )
    return (
        f"Maaf, tidak ada rute TransJakarta yang aktif dari {o} ke {d} pukul {qt} WIB. "
        "Banyak rute Non-BRT, Mikrotrans (JAK), dan shuttle (seperti 7W) hanya beroperasi sekitar 05:00-22:00. "
        "Coba cek di jam operasional siang atau lewat koridor BRT 24 jam terdekat."
    )


def format_ambiguous_reply(res: dict, lang: str) -> str:
    detail = res.get("detail", res)
    q = detail.get("query", "")
    cands = ", ".join(detail.get("candidates", []))
    if lang == "en":
        return f'"{q}" matches multiple locations in Jakarta. Which one do you mean: {cands}?'
    return f'Nama "{q}" mengacu ke beberapa lokasi di Jakarta. Maksudnya yang mana: {cands}?'


def format_not_found_reply(res: dict, lang: str) -> str:
    detail = res.get("detail", res)
    q = detail.get("query", "")
    sugs = detail.get("suggestions", [])
    if lang == "en":
        if sugs:
            return f'I could not find "{q}" in the TransJakarta database. Did you mean: {", ".join(sugs)}?'
        return f'Sorry, I could not find "{q}" in the TransJakarta Jakarta database. Please provide a Jakarta landmark, area, or bus stop name.'
    if sugs:
        return f'Maaf, lokasi "{q}" tidak ditemukan di database TransJakarta. Mungkin maksudnya: {", ".join(sugs)}?'
    return f'Maaf, lokasi "{q}" tidak ditemukan di database TransJakarta Jakarta. Coba sebutkan nama halte, stasiun, atau landmark di Jakarta.'


def format_nearest_reply(res: dict, lang: str, is_compare: bool = False, sibling_name: str | None = None) -> str:
    place = res["place"]
    stops = res.get("nearest_stops", [])[:5]
    if is_compare and sibling_name and len(stops) >= 2:
        # Highlight exact base stop vs sibling stop from nearest_stops
        primary = stops[0]
        sib = next((s for s in stops[1:] if s["stop_name"].lower() == sibling_name.lower()), stops[1])
        p_routes = ", ".join(primary["routes"][:8])
        s_routes = ", ".join(sib["routes"][:8])
        if lang == "en":
            return (
                f"Here is the difference around {place}:\n"
                f"- **{primary['stop_name']} [{primary['stop_type']}]** ({primary['distance_m']} m): routes {p_routes}\n"
                f"- **{sib['stop_name']} [{sib['stop_type']}]** ({sib['distance_m']} m): routes {s_routes}\n"
                f"Both are close to each other (~{sib['distance_m']} m walk)."
            )
        return (
            f"Perbedaan di sekitar {place}:\n"
            f"- **{primary['stop_name']} [{primary['stop_type']}]** ({primary['distance_m']} m): rute {p_routes}\n"
            f"- **{sib['stop_name']} [{sib['stop_type']}]** ({sib['distance_m']} m): rute {s_routes}\n"
            f"Keduanya berdekatan (sekitar {sib['distance_m']} m jalan kaki)."
        )
    if lang == "en":
        lines = [f"Nearest TransJakarta stops to {place}:"]
        for i, s in enumerate(stops, start=1):
            lines.append(
                f"{i}. **{s['stop_name']} [{s['stop_type']}]** ({s['distance_m']} m / ~{s['walk_min']} min walk) — routes: {', '.join(s['routes'][:6])}"
            )
        return "\n".join(lines)
    lines = [f"Halte/stop TransJakarta terdekat dari {place}:"]
    for i, s in enumerate(stops, start=1):
        lines.append(
            f"{i}. **{s['stop_name']} [{s['stop_type']}]** ({s['distance_m']} m / ~{s['walk_min']} menit jalan) — rute: {', '.join(s['routes'][:6])}"
        )
    return "\n".join(lines)


def format_route_info_reply(res: dict, lang: str) -> str:
    fare_str = f"Rp {res['fare_idr']:,}"
    if lang == "en":
        lines = [
            f"**{res['route']}** — {res['name']} ({res['category']})",
            f"Hours: {res['operating_hours']} | Fare: {fare_str}",
        ]
        for d in res.get("directions", []):
            sample_stops = " → ".join(d["stops"][:6]) + (" → ... → " + d["stops"][-1] if len(d["stops"]) > 6 else "")
            lines.append(f"- Arah **{d['headsign']}** ({d['num_stops']} stops): {sample_stops}")
        return "\n".join(lines)
    fare_id = fare_str.replace(",", ".")
    lines = [
        f"**{res['route']}** — {res['name']} ({res['category']})",
        f"Jam operasional: {res['operating_hours']} | Tarif: {fare_id}",
    ]
    for d in res.get("directions", []):
        sample_stops = " → ".join(d["stops"][:6]) + (" → ... → " + d["stops"][-1] if len(d["stops"]) > 6 else "")
        lines.append(f"- Arah **{d['headsign']}** ({d['num_stops']} halte/stop): {sample_stops}")
    return "\n".join(lines)


def make_tool_call_msg(name: str, args: dict, call_id: str) -> dict:
    # IMPORTANT: arguments MUST be a dict (not JSON string) for Qwen3.5 Jinja template!
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": args},
            }
        ],
    }


def verify_sample(sample: dict) -> list[str]:
    errs = []
    msgs = sample["messages"]
    for i, m in enumerate(msgs):
        if m["role"] == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                if not isinstance(tc["function"]["arguments"], dict):
                    errs.append(f"non-dict args in {sample['category']}")
        if m["role"] == "tool":
            payload = json.loads(m["content"])
            # Find following assistant reply
            reply = msgs[i + 1]["content"] if i + 1 < len(msgs) and msgs[i + 1]["role"] == "assistant" else ""
            if not reply:
                errs.append(f"missing assistant reply in {sample['category']}")
                continue
            if payload.get("status") == "ok" and "options" in payload:
                for opt in payload["options"]:
                    for step in opt.get("steps", []):
                        m_take = re.match(r"Take .+? ([A-Za-z0-9.-]+) \(arah .+?\) from (.+?) \[", step)
                        if m_take:
                            rcode, bstop = m_take.group(1), m_take.group(2)
                            if rcode not in reply:
                                errs.append(f"missing route {rcode} in reply ({sample['category']})")
                            if bstop not in reply:
                                errs.append(f"missing board stop {bstop} in reply ({sample['category']})")
                        m_al = re.search(r" to (.+?) \[(?:BRT|non-BRT|MRT|LRT Jakarta|LRT Jabodebek|KRL|KA Bandara)\] \(\d+ stops?", step)
                        if m_al and m_al.group(1) not in reply:
                            errs.append(f"missing alight stop {m_al.group(1)} in reply ({sample['category']})")
            elif payload.get("status") == "ok" and "stops" in payload:
                if payload["stops"]:
                    first_name = payload["stops"][0].split(" [")[0]
                    if first_name not in reply:
                        errs.append(f"missing first nearest stop {first_name} ({sample['category']})")
            elif payload.get("status") == "ok" and "directions" in payload:
                if str(payload["route"]) not in reply:
                    errs.append(f"missing route code {payload['route']} ({sample['category']})")
    return errs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate grounded TransJakarta LoRA dataset.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-target", type=int, default=1800)
    parser.add_argument("--val-target", type=int, default=180)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    router = TJRouter(DEFAULT_DB)

    # Collect POI query variants
    poi_names = []
    for p in JAKARTA_POIS:
        variants = [p["name"]] + p.get("aliases", [])[:3]
        poi_names.append((p["name"], variants))

    brt_stops = [s for s in router.stop_list if s["is_brt"]]
    rail_stops = [s for s in router.stop_list if s.get("mode", "tj") != "tj"]
    mikro_stops = [
        s for s in router.stop_list
        if not s["is_brt"] and s.get("mode", "tj") == "tj" and s["routes"] and all(rt.startswith("JAK.") for rt in s["routes"])
    ]
    non_brt_stops = [s for s in router.stop_list if not s["is_brt"] and s.get("mode", "tj") == "tj"]

    # Collect BRT / non-BRT sibling pairs (same-base-name within 500m)
    sibling_pairs = []
    for b in brt_stops:
        bn = b["name"].lower()
        if bn in ("pluit", "mayestik"):
            continue
        for nb in non_brt_stops:
            nbn = nb["name"].lower()
            if (nbn.startswith(bn + " ") or nbn == bn) and haversine_m(b["lat"], b["lon"], nb["lat"], nb["lon"]) <= 500.0:
                sibling_pairs.append((b["name"], nb["name"]))
    # Dedup keeping up to 2 siblings per BRT stop
    seen_b = Counter()
    filtered_siblings = []
    for b_nm, nb_nm in sibling_pairs:
        if seen_b[b_nm] < 2:
            seen_b[b_nm] += 1
            filtered_siblings.append((b_nm, nb_nm))

    # Discover real ambiguous queries (excluding 'kuningan' which stays held out for eval)
    ambiguous_terms = []
    for cand in [
        "kuningan", "slipi", "pancoran", "cempaka", "tebet", "rawamangun", "karet",
        "matraman", "kalibata", "kebon", "pasar", "cikoko", "kemayoran", "salemba",
        "pramuka", "cipinang", "pondok", "senayan", "thamrin", "sudirman", "manggarai",
    ]:
        if cand in EXCLUDED_AMBIGUOUS:
            continue
        r = router.resolve_place(cand)
        if r["status"] == "ambiguous":
            ambiguous_terms.append(cand)
    print(f"Found {len(ambiguous_terms)} ambiguous terms (excl. held-out): {ambiguous_terms}")
    print(f"Found {len(filtered_siblings)} BRT/non-BRT sibling pairs (excl. Pluit/Mayestik)")

    all_routes = [
        r["short_name"] for r in router.routes.values()
        if r["short_name"].lower() not in EXCLUDED_ROUTE_INFO
    ]

    total_needed = args.train_target + args.val_target
    targets = {
        "poi_route": int(total_needed * 0.36),
        "brt_nonbrt_sibling": int(total_needed * 0.12),
        "time_night": int(total_needed * 0.10),
        "brt_only": int(total_needed * 0.05),
        "nearest_and_compare": int(total_needed * 0.09),
        "route_info": int(total_needed * 0.05),
        "ambiguous_notfound_walk": int(total_needed * 0.05),
        "followup_2turn": int(total_needed * 0.18),
    }
    # Top up poi_route to exact total
    targets["poi_route"] += total_needed - sum(targets.values())

    def pick_lang() -> str:
        return "en" if rng.random() < 0.30 else "id"

    def random_poi_variant() -> tuple[str, str]:
        canon, vars_ = rng.choice(poi_names)
        return canon, rng.choice(vars_)

    def random_place(include_mikro: bool = False) -> tuple[str, str]:
        roll = rng.random()
        if include_mikro and roll < 0.20:
            s = rng.choice(mikro_stops)
            return s["name"], s["name"]
        if rail_stops and roll < 0.42:
            s = rng.choice(rail_stops)
            return s["name"], s["name"]
        if roll < 0.78:
            return random_poi_variant()
        if roll < 0.90:
            s = rng.choice(brt_stops)
            return s["name"], s["name"]
        s = rng.choice(non_brt_stops)
        return s["name"], s["name"]

    def _cap_opts(res_obj: dict, max_opts: int) -> dict:
        if res_obj.get("status") == "ok" and len(res_obj.get("options", [])) > max_opts:
            cp = dict(res_obj)
            cp["options"] = cp["options"][:max_opts]
            return cp
        return res_obj

    def build_route_sample(
        cat: str,
        orig_arg: str,
        dest_arg: str,
        user_text: str,
        lang: str,
        time_arg: str | None = None,
        brt_only: bool = False,
        actual_time: str = "10:00",
    ) -> dict | None:
        if is_excluded_pair(orig_arg, dest_arg):
            return None
        res = router.find_route(
            orig_arg, dest_arg,
            time_str=time_arg or actual_time,
            day="mon",
            brt_only=brt_only,
        )
        if res.get("status") not in ("ok", "no_route"):
            return None
        if res["status"] == "ok" and res.get("origin") == res.get("destination"):
            return None
        # Keep 3 options on ~30% of single-turn samples, 2 options on ~70% to keep training fast & sharp
        cap_n = 3 if rng.random() < 0.30 else 2
        llm_view = format_tool_for_llm("find_route", _cap_opts(res, cap_n))
        if res["status"] == "ok":
            reply = format_route_reply_id(llm_view, rng) if lang == "id" else format_route_reply_en(llm_view, rng)
        else:
            reply = format_no_route_reply(llm_view, lang)
        tool_args: dict = {"origin": orig_arg, "destination": dest_arg}
        if time_arg:
            tool_args["time"] = time_arg
        if brt_only:
            tool_args["brt_only"] = True
        pair_key = tuple(sorted(norm_pair(res.get("origin", orig_arg), res.get("destination", dest_arg))))
        return {
            "category": cat,
            "lang": lang,
            "split_key": f"pair:{pair_key[0]}|{pair_key[1]}",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
                make_tool_call_msg("find_route", tool_args, "call_1"),
                {"role": "tool", "content": json.dumps(llm_view, ensure_ascii=False)},
                {"role": "assistant", "content": reply},
            ],
        }

    samples: list[dict] = []
    seen_texts: set[str] = set()

    def add_sample(s: dict | None, cat_counts: Counter) -> bool:
        if not s:
            return False
        ut = s["messages"][1]["content"].strip().lower()
        if ut in seen_texts:
            return False
        errs = verify_sample(s)
        if errs:
            return False
        seen_texts.add(ut)
        samples.append(s)
        cat_counts[s["category"]] += 1
        return True

    cat_counts = Counter()

    # 1. POI / Stop / Mikrotrans daytime routes
    attempts = 0
    while cat_counts["poi_route"] < targets["poi_route"] and attempts < targets["poi_route"] * 8:
        attempts += 1
        _, o = random_place(include_mikro=True)
        _, d = random_place(include_mikro=True)
        if o.lower() == d.lower():
            continue
        lang = pick_lang()
        tmpl = rng.choice(ID_ROUTE_TEMPLATES if lang == "id" else EN_ROUTE_TEMPLATES)
        text = tmpl.format(o=o, d=d)
        add_sample(build_route_sample("poi_route", o, d, text, lang), cat_counts)

    # 2. BRT vs non-BRT sibling routes
    attempts = 0
    while cat_counts["brt_nonbrt_sibling"] < targets["brt_nonbrt_sibling"] and attempts < targets["brt_nonbrt_sibling"] * 10:
        attempts += 1
        b_nm, nb_nm = rng.choice(filtered_siblings)
        _, other = random_place(include_mikro=False)
        use_nb = rng.random() < 0.6
        if use_nb:
            # Either exact sibling name or explicit "non BRT"
            if rng.random() < 0.55:
                src_label, src_arg = nb_nm, nb_nm
            else:
                src_label, src_arg = f"{b_nm} non BRT", f"{b_nm} non BRT"
        else:
            src_label, src_arg = f"Halte {b_nm} BRT", f"{b_nm} BRT"
        if rng.random() < 0.5:
            o_lbl, o_arg, d_lbl, d_arg = src_label, src_arg, other, other
        else:
            o_lbl, o_arg, d_lbl, d_arg = other, other, src_label, src_arg
        if is_excluded_pair(o_arg, d_arg):
            continue
        # Verify qualifier actually resolves cleanly
        ro = router.resolve_place(o_arg)
        rd = router.resolve_place(d_arg)
        if ro["status"] != "ok" or rd["status"] != "ok":
            continue
        lang = pick_lang()
        tmpl = rng.choice(ID_ROUTE_TEMPLATES if lang == "id" else EN_ROUTE_TEMPLATES)
        add_sample(build_route_sample("brt_nonbrt_sibling", o_arg, d_arg, tmpl.format(o=o_lbl, d=d_lbl), lang), cat_counts)

    # 3. Time-aware & Night / AMARI + no_route
    attempts = 0
    no_route_count = 0
    while cat_counts["time_night"] < targets["time_night"] and attempts < targets["time_night"] * 15:
        attempts += 1
        lang = pick_lang()
        t_phrase, t_hhmm = rng.choice(ID_TIME_PHRASINGS if lang == "id" else EN_TIME_PHRASINGS)
        # Bias ~60% late night (>=22:00) so model learns both AMARI and honest no_route
        if rng.random() < 0.6 and t_hhmm < "22:00":
            continue
        _, o = random_place(include_mikro=(t_hhmm >= "22:00" and no_route_count < targets["time_night"] // 3))
        _, d = random_place(include_mikro=False)
        if o.lower() == d.lower():
            continue
        if lang == "id":
            text = rng.choice([
                f"{t_phrase} dari {o} ke {d} masih ada busway ga?",
                f"kalo {t_phrase}, dr {o} ke {d} naik tj apa?",
                f"dari {o} ke {d} {t_phrase} naik apa ya?",
            ])
        else:
            text = rng.choice([
                f"Is there a TransJakarta bus from {o} to {d} {t_phrase}?",
                f"How do I go from {o} to {d} {t_phrase}?",
            ])
        s = build_route_sample("time_night", o, d, text, lang, time_arg=t_hhmm, actual_time=t_hhmm)
        if s:
            tp = json.loads(s["messages"][3]["content"])
            if tp["status"] == "no_route" and no_route_count >= targets["time_night"] // 2:
                continue
            if add_sample(s, cat_counts) and tp["status"] == "no_route":
                no_route_count += 1

    # 4. BRT-only filter
    attempts = 0
    while cat_counts["brt_only"] < targets["brt_only"] and attempts < targets["brt_only"] * 10:
        attempts += 1
        o = rng.choice(brt_stops)["name"]
        d = rng.choice(brt_stops)["name"]
        if o == d:
            continue
        lang = pick_lang()
        if lang == "id":
            text = rng.choice([
                f"dari {o} ke {d} naik BRT aja tanpa mikrotrans ya",
                f"mau ke {d} dari {o}, khusus koridor BRT aja dong",
                f"rute {o} ke {d} yang BRT doang apa?",
            ])
        else:
            text = rng.choice([
                f"From {o} to {d}, BRT corridors only please",
                f"Show me BRT-only route from {o} to {d}",
            ])
        add_sample(build_route_sample("brt_only", o, d, text, lang, brt_only=True), cat_counts)

    # 5. nearest_stops & BRT vs non-BRT comparison
    attempts = 0
    compare_target = targets["nearest_and_compare"] // 2
    compare_done = 0
    while cat_counts["nearest_and_compare"] < targets["nearest_and_compare"] and attempts < targets["nearest_and_compare"] * 10:
        attempts += 1
        lang = pick_lang()
        if compare_done < compare_target:
            b_nm, nb_nm = rng.choice(filtered_siblings)
            if b_nm.lower() in EXCLUDED_NEAREST:
                continue
            res = router.nearest_stops(b_nm)
            if res["status"] != "ok":
                continue
            if lang == "id":
                text = rng.choice([
                    f"bedanya halte {b_nm} sama {nb_nm} apa ya? rute terdekatnya apa?",
                    f"apa beda {b_nm} dan {nb_nm}? naik rute apa aja di situ?",
                    f"bandingin halte {b_nm} sama {nb_nm} dong",
                ])
            else:
                text = rng.choice([
                    f"What's the difference between {b_nm} and {nb_nm} stops? What routes serve them?",
                    f"Compare {b_nm} vs {nb_nm} bus stops",
                ])
            llm_view = format_tool_for_llm("nearest_stops", res)
            reply = format_nearest_reply(res, lang, is_compare=True, sibling_name=nb_nm)
            s = {
                "category": "nearest_and_compare",
                "lang": lang,
                "split_key": f"near:{b_nm.lower()}",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": text},
                    make_tool_call_msg("nearest_stops", {"place": b_nm}, "call_1"),
                    {"role": "tool", "content": json.dumps(llm_view, ensure_ascii=False)},
                    {"role": "assistant", "content": reply},
                ],
            }
            if add_sample(s, cat_counts):
                compare_done += 1
        else:
            canon, var = random_poi_variant()
            if canon.lower() in EXCLUDED_NEAREST or var.lower() in EXCLUDED_NEAREST:
                continue
            res = router.nearest_stops(var)
            if res["status"] != "ok":
                continue
            if lang == "id":
                text = rng.choice([
                    f"halte tj paling deket dari {var} apa ya?",
                    f"halte busway terdekat dari {var} mana?",
                    f"deket {var} ada halte tj apa aja?",
                ])
            else:
                text = rng.choice([
                    f"What is the nearest TransJakarta stop to {var}?",
                    f"Closest TJ bus stops near {var}?",
                ])
            llm_view = format_tool_for_llm("nearest_stops", res)
            reply = format_nearest_reply(res, lang)
            s = {
                "category": "nearest_and_compare",
                "lang": lang,
                "split_key": f"near:{canon.lower()}",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": text},
                    make_tool_call_msg("nearest_stops", {"place": var}, "call_1"),
                    {"role": "tool", "content": json.dumps(llm_view, ensure_ascii=False)},
                    {"role": "assistant", "content": reply},
                ],
            }
            add_sample(s, cat_counts)

    # 6. route_info
    attempts = 0
    while cat_counts["route_info"] < targets["route_info"] and attempts < targets["route_info"] * 8:
        attempts += 1
        rcode = rng.choice(all_routes)
        res = router.route_info(rcode)
        if res["status"] != "ok":
            continue
        lang = pick_lang()
        if lang == "id":
            text = rng.choice([
                f"Koridor {rcode} lewat mana aja ya?",
                f"jam operasional rute {rcode} sama tarifnya berapa?",
                f"info rute {rcode} dong",
                f"TJ {rcode} rutenya kemana aja?",
            ])
        else:
            text = rng.choice([
                f"What stops does route {rcode} serve?",
                f"Operating hours and fare for TransJakarta {rcode}?",
                f"Tell me about corridor {rcode}",
            ])
        reply = format_route_info_reply(res, lang)
        # Compact tool JSON like assistant._exec_tool does
        res_compact = dict(res)
        res_compact["directions"] = [
            (dict(d, stops=d["stops"][:12] + ["..."] + d["stops"][-12:]) if len(d.get("stops", [])) > 28 else d)
            for d in res.get("directions", [])
        ]
        s = {
            "category": "route_info",
            "lang": lang,
            "split_key": f"info:{rcode.lower()}",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text},
                make_tool_call_msg("route_info", {"route": rcode}, "call_1"),
                {"role": "tool", "content": json.dumps(res_compact, ensure_ascii=False)},
                {"role": "assistant", "content": reply},
            ],
        }
        add_sample(s, cat_counts)

    # 7. ambiguous, not_found, walkable same-spot
    attempts = 0
    while cat_counts["ambiguous_notfound_walk"] < targets["ambiguous_notfound_walk"] and attempts < targets["ambiguous_notfound_walk"] * 12:
        attempts += 1
        lang = pick_lang()
        kind_roll = rng.random()
        if kind_roll < 0.45 and ambiguous_terms:
            amb = rng.choice(ambiguous_terms)
            _, dest = random_poi_variant()
            res = router.find_route(amb, dest, time_str="10:00", day="mon")
            if res["status"] != "ambiguous":
                continue
            text = (
                rng.choice([
                    f"dari {amb} ke {dest} naik tj apa?",
                    f"dr {amb} mau ke {dest} naik busway mana?",
                    f"halte terdekat di {amb} apa ya?",
                ])
                if lang == "id"
                else f"How do I get from {amb} to {dest} by TransJakarta?"
            )
            use_near = "terdekat" in text
            if use_near:
                res = router.nearest_stops(amb)
                if res["status"] != "ambiguous":
                    continue
                tc = make_tool_call_msg("nearest_stops", {"place": amb}, "call_1")
            else:
                tc = make_tool_call_msg("find_route", {"origin": amb, "destination": dest}, "call_1")
            reply = format_ambiguous_reply(res, lang)
            s = {
                "category": "ambiguous_notfound_walk",
                "lang": lang,
                "split_key": f"amb:{amb}",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": text},
                    tc,
                    {"role": "tool", "content": json.dumps(res, ensure_ascii=False)},
                    {"role": "assistant", "content": reply},
                ],
            }
            add_sample(s, cat_counts)
        elif kind_roll < 0.85:
            unk = rng.choice(UNKNOWN_PLACES)
            _, dest = random_poi_variant()
            res = router.find_route(unk, dest, time_str="10:00", day="mon")
            if res["status"] != "not_found":
                continue
            text = (
                f"dari {unk} ke {dest} naik tj apa ya?"
                if lang == "id"
                else f"How can I take TransJakarta from {unk} to {dest}?"
            )
            reply = format_not_found_reply(res, lang)
            s = {
                "category": "ambiguous_notfound_walk",
                "lang": lang,
                "split_key": f"unk:{unk.lower()}",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": text},
                    make_tool_call_msg("find_route", {"origin": unk, "destination": dest}, "call_1"),
                    {"role": "tool", "content": json.dumps(res, ensure_ascii=False)},
                    {"role": "assistant", "content": reply},
                ],
            }
            add_sample(s, cat_counts)
        else:
            b_nm, nb_nm = rng.choice(filtered_siblings)
            res = router.find_route(b_nm, nb_nm, time_str="10:00", day="mon")
            if res["status"] != "ok" or res["options"][0].get("legs"):
                continue
            text = (
                f"dari {b_nm} ke {nb_nm} naik tj apa?"
                if lang == "id"
                else f"What bus should I take from {b_nm} to {nb_nm}?"
            )
            llm_view = format_tool_for_llm("find_route", res)
            reply = format_route_reply_id(llm_view, rng) if lang == "id" else format_route_reply_en(llm_view, rng)
            s = {
                "category": "ambiguous_notfound_walk",
                "lang": lang,
                "split_key": f"walk:{b_nm.lower()}",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": text},
                    make_tool_call_msg("find_route", {"origin": b_nm, "destination": nb_nm}, "call_1"),
                    {"role": "tool", "content": json.dumps(llm_view, ensure_ascii=False)},
                    {"role": "assistant", "content": reply},
                ],
            }
            add_sample(s, cat_counts)

    # 8. Multi-turn follow-up conversations (2-turn & 3-turn: change dest, change origin, chain, disambig+followup, reverse, night, brt_only)
    CHANGE_DEST_EN = [
        "how about going to {d2}?",
        "what about going to {d2} instead?",
        "change destination to {d2}",
        "and how do I get to {d2}?",
        "what if I want to go to {d2}?",
        "how about {d2}?",
    ]
    CHANGE_DEST_ID = [
        "kalo ke {d2} gimana?",
        "kalo tujuannya ganti ke {d2}?",
        "gimana kalo mau ke {d2} aja?",
        "terus kalo ke {d2} naik apa?",
        "kalo mau ke {d2}?",
        "ganti tujuan ke {d2} dong",
    ]
    CHANGE_ORIG_EN = [
        "what if I leave from {o2} instead?",
        "how about starting from {o2}?",
        "and if I'm at {o2}?",
    ]
    CHANGE_ORIG_ID = [
        "kalo berangkat dari {o2} gimana?",
        "kalo dari {o2} aja?",
        "misal gw naiknya dari {o2}?",
    ]
    CHAIN_NEXT_EN = [
        "from there, how do I get to {d2}?",
        "after that, how do I go to {d2}?",
        "then from there to {d2}?",
    ]
    CHAIN_NEXT_ID = [
        "terus dari situ ke {d2} naik apa?",
        "habis itu lanjut ke {d2} gimana?",
        "dari sana mau ke {d2} naik tj apa?",
    ]

    fu_weights = [
        ("change_dest", 0.30),
        ("change_orig", 0.14),
        ("chain_next", 0.14),
        ("ambig_then_change_dest", 0.16),
        ("reverse", 0.10),
        ("night", 0.08),
        ("brt_only", 0.08),
    ]
    fu_names = [x[0] for x in fu_weights]
    fu_probs = [x[1] for x in fu_weights]

    def _fmt_reply(res_obj: dict, view_obj: dict, lang_code: str) -> str:
        if res_obj["status"] == "ok":
            return format_route_reply_id(view_obj, rng) if lang_code == "id" else format_route_reply_en(view_obj, rng)
        return format_no_route_reply(view_obj, lang_code)

    attempts = 0
    while cat_counts["followup_2turn"] < targets["followup_2turn"] and attempts < targets["followup_2turn"] * 18:
        attempts += 1
        fu_kind = rng.choices(fu_names, weights=fu_probs, k=1)[0]
        lang = pick_lang()

        if fu_kind == "ambig_then_change_dest" and ambiguous_terms:
            _, o = random_poi_variant()
            amb = rng.choice(ambiguous_terms)
            _, d2 = random_poi_variant()
            if o.lower() == d2.lower() or is_excluded_pair(o, d2):
                continue
            r1 = router.find_route(o, amb, time_str="10:00", day="mon")
            if r1["status"] != "ambiguous":
                continue
            cands = r1.get("detail", r1).get("candidates", [])
            if not cands:
                continue
            picked = rng.choice(cands[:3])
            if is_excluded_pair(o, picked) or picked.lower() == o.lower() or picked.lower() == d2.lower():
                continue
            r2 = router.find_route(o, picked, time_str="10:00", day="mon")
            r3 = router.find_route(o, d2, time_str="10:00", day="mon")
            if r2["status"] != "ok" or r3["status"] != "ok":
                continue
            if r2.get("origin") == r2.get("destination") or r3.get("origin") == r3.get("destination"):
                continue
            v2 = format_tool_for_llm("find_route", _cap_opts(r2, 1))
            v3 = format_tool_for_llm("find_route", _cap_opts(r3, 2))
            t1_user = rng.choice(ID_ROUTE_TEMPLATES if lang == "id" else EN_ROUTE_TEMPLATES).format(o=o, d=amb)
            t2_user = rng.choice([picked, f"{picked}?", f"yang {picked}" if lang == "id" else f"I mean {picked}"])
            t3_user = rng.choice(CHANGE_DEST_ID if lang == "id" else CHANGE_DEST_EN).format(d2=d2)
            pair_key = tuple(sorted(norm_pair(r3["origin"], r3["destination"])))
            s = {
                "category": "followup_2turn",
                "lang": lang,
                "split_key": f"pair:{pair_key[0]}|{pair_key[1]}",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": t1_user},
                    make_tool_call_msg("find_route", {"origin": o, "destination": amb}, "call_1"),
                    {"role": "tool", "content": json.dumps(r1, ensure_ascii=False)},
                    {"role": "assistant", "content": format_ambiguous_reply(r1, lang)},
                    {"role": "user", "content": t2_user},
                    make_tool_call_msg("find_route", {"origin": o, "destination": picked}, "call_2"),
                    {"role": "tool", "content": json.dumps(v2, ensure_ascii=False)},
                    {"role": "assistant", "content": _fmt_reply(r2, v2, lang)},
                    {"role": "user", "content": t3_user},
                    make_tool_call_msg("find_route", {"origin": o, "destination": d2}, "call_3"),
                    {"role": "tool", "content": json.dumps(v3, ensure_ascii=False)},
                    {"role": "assistant", "content": _fmt_reply(r3, v3, lang)},
                ],
            }
            add_sample(s, cat_counts)
            continue

        _, o = random_poi_variant()
        _, d = random_poi_variant()
        if o.lower() == d.lower() or is_excluded_pair(o, d):
            continue
        r1 = router.find_route(o, d, time_str="10:00", day="mon")
        if r1["status"] != "ok" or r1.get("origin") == r1.get("destination"):
            continue

        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": rng.choice(ID_ROUTE_TEMPLATES if lang == "id" else EN_ROUTE_TEMPLATES).format(o=o, d=d)},
            make_tool_call_msg("find_route", {"origin": o, "destination": d}, "call_1"),
        ]
        v1 = format_tool_for_llm("find_route", _cap_opts(r1, 1))
        msgs.append({"role": "tool", "content": json.dumps(v1, ensure_ascii=False)})
        msgs.append({"role": "assistant", "content": _fmt_reply(r1, v1, lang)})

        if fu_kind == "change_dest":
            _, d2 = random_poi_variant()
            if d2.lower() in (o.lower(), d.lower()) or is_excluded_pair(o, d2):
                continue
            t2_args = {"origin": o, "destination": d2}
            t2_user = rng.choice(CHANGE_DEST_ID if lang == "id" else CHANGE_DEST_EN).format(d2=d2)
            r2 = router.find_route(o, d2, time_str="10:00", day="mon")
        elif fu_kind == "change_orig":
            _, o2 = random_poi_variant()
            if o2.lower() in (o.lower(), d.lower()) or is_excluded_pair(o2, d):
                continue
            t2_args = {"origin": o2, "destination": d}
            t2_user = rng.choice(CHANGE_ORIG_ID if lang == "id" else CHANGE_ORIG_EN).format(o2=o2)
            r2 = router.find_route(o2, d, time_str="10:00", day="mon")
        elif fu_kind == "chain_next":
            _, d2 = random_poi_variant()
            if d2.lower() in (o.lower(), d.lower()) or is_excluded_pair(d, d2):
                continue
            t2_args = {"origin": d, "destination": d2}
            t2_user = rng.choice(CHAIN_NEXT_ID if lang == "id" else CHAIN_NEXT_EN).format(d2=d2)
            r2 = router.find_route(d, d2, time_str="10:00", day="mon")
        elif fu_kind == "reverse":
            t2_args = {"origin": d, "destination": o}
            t2_user = rng.choice(["kalo pulangnya gimana?", "kalau baliknya naik apa?"]) if lang == "id" else rng.choice(["And how about going back?", "How do I get back?"])
            r2 = router.find_route(d, o, time_str="10:00", day="mon")
        elif fu_kind == "night":
            t2_args = {"origin": o, "destination": d, "time": "23:00"}
            t2_user = "kalo jam 11 malem masih ada?" if lang == "id" else "What if I go at 11pm?"
            r2 = router.find_route(o, d, time_str="23:00", day="mon")
        else:
            t2_args = {"origin": o, "destination": d, "brt_only": True}
            t2_user = "kalo BRT aja tanpa mikrotrans?" if lang == "id" else "What if I only take BRT?"
            r2 = router.find_route(o, d, time_str="10:00", day="mon", brt_only=True)

        if r2["status"] not in ("ok", "no_route"):
            continue
        if r2["status"] == "ok" and r2.get("origin") == r2.get("destination"):
            continue
        v2 = format_tool_for_llm("find_route", _cap_opts(r2, 2))
        msgs.append({"role": "user", "content": t2_user})
        msgs.append(make_tool_call_msg("find_route", t2_args, "call_2"))
        msgs.append({"role": "tool", "content": json.dumps(v2, ensure_ascii=False)})
        msgs.append({"role": "assistant", "content": _fmt_reply(r2, v2, lang)})

        # Occasionally add a 3rd turn (e.g. another destination change or return trip)
        if fu_kind == "change_dest" and rng.random() < 0.30 and r2["status"] == "ok":
            cur_o = t2_args["origin"]
            cur_d = t2_args["destination"]
            if rng.random() < 0.6:
                _, d3 = random_poi_variant()
                if d3.lower() not in (cur_o.lower(), cur_d.lower(), d.lower()) and not is_excluded_pair(cur_o, d3):
                    r3 = router.find_route(cur_o, d3, time_str="10:00", day="mon")
                    if r3["status"] == "ok" and r3.get("origin") != r3.get("destination"):
                        v3 = format_tool_for_llm("find_route", _cap_opts(r3, 1))
                        t3_user = rng.choice(CHANGE_DEST_ID if lang == "id" else CHANGE_DEST_EN).format(d2=d3)
                        msgs.append({"role": "user", "content": t3_user})
                        msgs.append(make_tool_call_msg("find_route", {"origin": cur_o, "destination": d3}, "call_3"))
                        msgs.append({"role": "tool", "content": json.dumps(v3, ensure_ascii=False)})
                        msgs.append({"role": "assistant", "content": _fmt_reply(r3, v3, lang)})
            else:
                r3 = router.find_route(cur_d, cur_o, time_str="10:00", day="mon")
                if r3["status"] == "ok" and r3.get("origin") != r3.get("destination"):
                    v3 = format_tool_for_llm("find_route", _cap_opts(r3, 1))
                    t3_user = "kalo pulangnya gimana?" if lang == "id" else "And how about going back?"
                    msgs.append({"role": "user", "content": t3_user})
                    msgs.append(make_tool_call_msg("find_route", {"origin": cur_d, "destination": cur_o}, "call_3"))
                    msgs.append({"role": "tool", "content": json.dumps(v3, ensure_ascii=False)})
                    msgs.append({"role": "assistant", "content": _fmt_reply(r3, v3, lang)})

        pair_key = tuple(sorted(norm_pair(r1["origin"], r1["destination"])))
        s = {
            "category": "followup_2turn",
            "lang": lang,
            "split_key": f"pair:{pair_key[0]}|{pair_key[1]}",
            "messages": msgs,
        }
        add_sample(s, cat_counts)

    # Disjoint train/val split by split_key
    rng.shuffle(samples)
    val_keys: set[str] = set()
    val_rows: list[dict] = []
    train_rows: list[dict] = []

    # Group by split_key so identical (origin, dest) pairs never leak between train and val
    by_key: dict[str, list[dict]] = {}
    for s in samples:
        by_key.setdefault(s["split_key"], []).append(s)
    keys = list(by_key.keys())
    rng.shuffle(keys)
    for k in keys:
        group = by_key[k]
        if len(val_rows) + len(group) <= args.val_target and len(group) <= 3:
            val_keys.add(k)
            val_rows.extend(group)
        else:
            train_rows.extend(group)

    # Final integrity audit
    total_errs = 0
    for s in train_rows + val_rows:
        errs = verify_sample(s)
        if errs:
            total_errs += len(errs)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.out_dir / "train.jsonl"
    val_path = args.out_dir / "val.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for s in train_rows:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8") as f:
        for s in val_rows:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"\nGenerated {len(train_rows)} train + {len(val_rows)} val examples (verification_errors={total_errs})")
    print("Category counts:", dict(cat_counts))
    print("Language counts (train):", dict(Counter(s["lang"] for s in train_rows)))
    print("Language counts (val):  ", dict(Counter(s["lang"] for s in val_rows)))
    print(f"Saved: {train_path} ({train_path.stat().st_size/1024:.0f} KB), {val_path} ({val_path.stat().st_size/1024:.0f} KB)")

    print("\n--- SAMPLE PREVIEW (train[0]) ---")
    p0 = train_rows[0]
    print(f"category={p0['category']} lang={p0['lang']}")
    for m in p0["messages"][1:]:
        print(f"  [{m['role']}] {str(m.get('tool_calls') or m.get('content'))[:280]}")


if __name__ == "__main__":
    main()
