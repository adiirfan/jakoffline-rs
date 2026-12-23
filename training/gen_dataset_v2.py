#!/usr/bin/env python3
"""Generate LoRA v2 dataset by preserving 100% of v1 (zero regression!) and adding
diverse multi-stop (waypoints) + GPS-origin + mobile-prompt tool-call examples.

Outputs:
  finetune/train_v2.jsonl  (~2,650 examples: 1,800 v1 + ~850 v2 multi-stop & GPS)
  finetune/val_v2.jsonl    (~265 examples: 180 v1 + ~85 v2 multi-stop & GPS)
"""

import json
import random
from collections import Counter
from pathlib import Path

from assistant import SYSTEM_PROMPT
from pois_jakarta import JAKARTA_POIS
from router import DEFAULT_DB, TJRouter

BASE_DIR = Path(__file__).resolve().parent
FINETUNE_DIR = BASE_DIR / "finetune"

# Keep held-out evaluation places/triples disjoint from training!
HELD_OUT_MULTI_TRIPLES = {
    ("pik", "velbak", "manggarai"),
    ("pik 2", "velbak", "manggarai"),
    ("pik 2", "grand indonesia", "manggarai"),
    ("pik 2", "senayan", "manggarai"),
    ("pik", "blok m", "kemang"),
    ("halte layur", "senayan", "blok m"),
    ("layur", "senayan", "blok m"),
    ("blok m", "grand indonesia", "kota tua"),
}

MOBILE_SYSTEM_PROMPT = (
    "You are an offline Jakarta transit guide (TransJakarta, Mikrotrans, MRT, LRT, KRL, KA Bandara). "
    "Always call find_route before answering. Keep exact stop names/qualifiers and prior origin/destination on follow-ups."
)

# Diverse 3-stop templates (origin -> w1 -> dest)
ID_MULTI_3 = [
    "Mau pergi dari {o} terus ke {w1} terus ke {d}",
    "dari {o} ke {w1} terus ke {d} naik apa?",
    "gw dari {o} mau ke {w1} lalu ke {d}",
    "dari {o} ke {w1} habis itu ke {d} naik tj apa ya?",
    "gua mau jemput temen di {w1} dulu dari {o} baru pulang ke {d}",
    "dari {o} pengen makan di {w1}, abis makan lanjut ke {d}",
    "dari {o} mampir sebentar ke {w1} terus ke {d}",
    "mau ke {d} dari {o} tapi mampir {w1} dulu ya",
    "dari {o} sekalian ke {w1} sebelum ke {d}",
    "gua di {o}, mau ke {w1} dulu, kelar dari situ langsung ke {d}",
    "posisi di {o}, mau singgah di {w1} baru lanjut menuju {d}",
    "rute dari {o} lewat {w1} terus tujuan akhir {d}",
    "dr {o} mampir {w1} dlu trs ke {d}",
    "aku di {o}, mau ketemu orang di {w1} abis itu ke {d}",
    "dari {o} -> {w1} -> {d}",
    "kalo dari {o} mau ke {d} tapi harus ke {w1} dulu gimana?",
]

EN_MULTI_3 = [
    "From {o} to {w1} then to {d}",
    "How do I go from {o} to {w1} and then to {d}?",
    "Stop by {w1} on the way from {o} to {d}",
    "I need to stop by {w1} on the way from {o} to {d}",
    "From {o} to {d}, making a quick stop at {w1} first",
    "I'm at {o}, need to drop by {w1} before heading to {d}",
    "Going from {o} via {w1} to {d}",
    "Start at {o}, visit {w1}, then continue to {d}",
    "Can I go from {o} to {w1}, grab lunch, and then go to {d}?",
    "Route from {o} -> {w1} -> {d}",
    "I'm near {o} and want to go to {d}, stopping at {w1} along the way",
]

# Diverse 4-stop templates (origin -> w1 -> w2 -> dest)
ID_MULTI_4 = [
    "dari {o} terus ke {w1} terus ke {w2} terus ke {d}",
    "mau pergi dari {o} ke {w1} lalu ke {w2} habis itu ke {d}",
    "gua di {o}, mau mampir {w1} sama {w2} dulu baru ke {d}",
    "dari {o} ke {w1}, lanjut ke {w2}, terakhir ke {d}",
    "{o} -> {w1} -> {w2} -> {d}",
]

EN_MULTI_4 = [
    "From {o} to {w1}, then {w2}, and finally {d}",
    "Go from {o} to {w1} then to {w2} then to {d}",
    "I'm at {o}, stopping at {w1} and {w2} on the way to {d}",
    "{o} -> {w1} -> {w2} -> {d}",
]

# GPS-origin multi-stop (no origin in user text; origin comes from "User GPS nearest stop: ...")
ID_GPS_MULTI = [
    "Mau ke {w1} terus ke {d}",
    "mau mampir {w1} dulu baru ke {d}",
    "mau jemput temen di {w1} dulu abis itu pulang ke {d}",
    "ke {w1} lalu ke {d} naik apa?",
    "mau ke {d} tapi mampir {w1} dulu ya",
    "pengen makan di {w1} dulu baru lanjut ke {d}",
]

EN_GPS_MULTI = [
    "Go to {w1} then to {d}",
    "I want to stop by {w1} before heading to {d}",
    "Need to visit {w1} first, then go to {d}",
    "Take me to {d} with a stopover at {w1}",
]

# GPS-origin single-route (strengthens mobile prompt zero-regression!)
ID_GPS_SINGLE = [
    "Mau ke {d}",
    "ke {d} naik apa ya?",
    "gimana cara ke {d}?",
    "mau pulang ke {d}",
    "rute ke {d} dong",
]

EN_GPS_SINGLE = [
    "I want to go to {d}",
    "How do I get to {d}?",
    "Take me to {d}",
    "Route to {d} please",
]


def make_tool_call_msg(name: str, arguments: dict, call_id: str = "call_1") -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        ],
    }


def is_held_out(o: str, w1: str, d: str) -> bool:
    t = (o.lower().strip(), w1.lower().strip(), d.lower().strip())
    if t in HELD_OUT_MULTI_TRIPLES:
        return True
    # Also avoid exact Velbak+Manggarai or Senayan+Blok M pairs with PIK/Layur
    if ("pik" in t[0] and "velbak" in t[1] and "manggarai" in t[2]):
        return True
    if ("pik" in t[0] and ("grand indonesia" in t[1] or "senayan" in t[1]) and "manggarai" in t[2]):
        return True
    if ("layur" in t[0] and "senayan" in t[1] and "blok m" in t[2]):
        return True
    return False


def main() -> None:
    rng = random.Random(2026)
    v1_train_path = FINETUNE_DIR / "train.jsonl"
    v1_val_path = FINETUNE_DIR / "val.jsonl"
    assert v1_train_path.exists() and v1_val_path.exists(), "v1 train/val jsonl missing!"

    v1_train = [json.loads(line) for line in v1_train_path.open("r", encoding="utf-8") if line.strip()]
    v1_val = [json.loads(line) for line in v1_val_path.open("r", encoding="utf-8") if line.strip()]
    print(f"Loaded v1 dataset: {len(v1_train)} train + {len(v1_val)} val (100% preserved)")

    router = TJRouter(DEFAULT_DB)

    # Collect clean Jakarta/Jabodetabek place names (POIs + aliases + major BRT/rail stops)
    place_pool: list[str] = []
    for p in JAKARTA_POIS:
        nm = p["name"]
        if len(nm) <= 32:
            place_pool.append(nm)
        for al in p.get("aliases", [])[:2]:
            if 3 <= len(al) <= 24:
                place_pool.append(al)

    brt_stops = [
        s["name"]
        for s in router.stops.values()
        if (s["is_brt"] or s.get("mode", "tj") != "tj") and 4 <= len(s["name"]) <= 28
    ]
    place_pool.extend(brt_stops)
    place_pool = list(dict.fromkeys(place_pool))
    print(f"Place pool size: {len(place_pool)}")

    def pick_distinct(k: int) -> list[str]:
        while True:
            picks = rng.sample(place_pool, k)
            lows = [x.lower().strip() for x in picks]
            if len(set(lows)) == k:
                return picks

    new_samples: list[dict] = []

    def add_tool_only_sample(cat: str, lang: str, sys_prompt: str, user_txt: str, args: dict, split_key: str) -> None:
        # Concise grounded assistant response after tool call (keeps multi-turn consistency!)
        wp_str = args.get("waypoints", "")
        if wp_str:
            chain = " -> ".join([args["origin"], *wp_str.split("|"), args["destination"]])
            tool_resp = {
                "status": "ok",
                "waypoints": [args["origin"], *wp_str.split("|"), args["destination"]],
                "summary": f"Multi-stop route {chain}",
            }
            asst_reply = (
                f"Berikut rute multi-stop {chain} sesuai hasil router."
                if lang == "id"
                else f"Here is your multi-stop route {chain} from the offline router."
            )
        else:
            tool_resp = {
                "status": "ok",
                "origin": args["origin"],
                "destination": args["destination"],
            }
            asst_reply = (
                f"Berikut rute dari {args['origin']} ke {args['destination']}."
                if lang == "id"
                else f"Here is the route from {args['origin']} to {args['destination']}."
            )
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_txt},
            make_tool_call_msg("find_route", args, "call_1"),
            {"role": "tool", "content": json.dumps(tool_resp, ensure_ascii=False)},
            {"role": "assistant", "content": asst_reply},
        ]
        new_samples.append({
            "category": cat,
            "lang": lang,
            "split_key": split_key,
            "messages": msgs,
        })

    # 1. 420 three-stop multi-route examples (65% ID, 35% EN; 50% full prompt, 50% mobile prompt)
    count = 0
    while count < 440:
        o, w1, d = pick_distinct(3)
        if is_held_out(o, w1, d):
            continue
        lang = "id" if rng.random() < 0.65 else "en"
        tmpl = rng.choice(ID_MULTI_3 if lang == "id" else EN_MULTI_3)
        user_txt = tmpl.format(o=o, w1=w1, d=d)
        sys_p = MOBILE_SYSTEM_PROMPT if (count % 2 == 0) else SYSTEM_PROMPT
        args = {"origin": o, "destination": d, "waypoints": w1}
        add_tool_only_sample("multi_3stop", lang, sys_p, user_txt, args, f"m3:{o.lower()}|{w1.lower()}|{d.lower()}")
        count += 1

    # 2. 120 four-stop (2-waypoint) examples
    count = 0
    while count < 130:
        o, w1, w2, d = pick_distinct(4)
        if is_held_out(o, w1, d) or is_held_out(o, w2, d):
            continue
        lang = "id" if rng.random() < 0.65 else "en"
        tmpl = rng.choice(ID_MULTI_4 if lang == "id" else EN_MULTI_4)
        user_txt = tmpl.format(o=o, w1=w1, w2=w2, d=d)
        sys_p = MOBILE_SYSTEM_PROMPT if (count % 2 == 0) else SYSTEM_PROMPT
        args = {"origin": o, "destination": d, "waypoints": f"{w1}|{w2}"}
        add_tool_only_sample("multi_4stop", lang, sys_p, user_txt, args, f"m4:{o.lower()}|{w1.lower()}|{w2.lower()}|{d.lower()}")
        count += 1

    # 3. 160 GPS-origin multi-stop examples (exact mobile prompt format!)
    count = 0
    while count < 170:
        o, w1, d = pick_distinct(3)
        if is_held_out(o, w1, d):
            continue
        lang = "id" if rng.random() < 0.65 else "en"
        tmpl = rng.choice(ID_GPS_MULTI if lang == "id" else EN_GPS_MULTI)
        user_txt = tmpl.format(w1=w1, d=d)
        sys_p = f'{MOBILE_SYSTEM_PROMPT}\nUser GPS nearest stop: "{o}".'
        args = {"origin": o, "destination": d, "waypoints": w1}
        add_tool_only_sample("gps_multi", lang, sys_p, user_txt, args, f"gm:{o.lower()}|{w1.lower()}|{d.lower()}")
        count += 1

    # 4. 160 GPS-origin single-route examples (strengthens mobile prompt single-route zero-regression!)
    count = 0
    while count < 170:
        o, d = pick_distinct(2)
        lang = "id" if rng.random() < 0.65 else "en"
        tmpl = rng.choice(ID_GPS_SINGLE if lang == "id" else EN_GPS_SINGLE)
        user_txt = tmpl.format(d=d)
        sys_p = f'{MOBILE_SYSTEM_PROMPT}\nUser GPS nearest stop: "{o}".'
        args = {"origin": o, "destination": d}
        add_tool_only_sample("gps_single", lang, sys_p, user_txt, args, f"gs:{o.lower()}|{d.lower()}")
        count += 1

    # Disjoint 90/10 split for new v2 samples
    rng.shuffle(new_samples)
    val_cut = int(len(new_samples) * 0.10)
    v2_new_val = new_samples[:val_cut]
    v2_new_train = new_samples[val_cut:]

    train_all = v1_train + v2_new_train
    val_all = v1_val + v2_new_val
    rng.shuffle(train_all)

    train_out = FINETUNE_DIR / "train_v2.jsonl"
    val_out = FINETUNE_DIR / "val_v2.jsonl"
    with train_out.open("w", encoding="utf-8") as f:
        for row in train_all:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with val_out.open("w", encoding="utf-8") as f:
        for row in val_all:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Saved v2 dataset: {len(train_all)} train ({train_out.stat().st_size/1024:.0f} KB) + {len(val_all)} val ({val_out.stat().st_size/1024:.0f} KB)")
    print("New v2 category counts:", dict(Counter(r["category"] for r in new_samples)))


if __name__ == "__main__":
    main()
