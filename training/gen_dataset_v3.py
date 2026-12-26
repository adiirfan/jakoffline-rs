#!/usr/bin/env python3
"""Generate LoRA v3 dataset by preserving 100% of v1 + v2 (zero regression!) and adding:
  1. Seat-First / Early-Transfer (`prefer_seat: true`) single-turn, GPS-origin, and follow-up examples
  2. Real-world Jakarta commuter phrasing, abbreviations & typos (single-route & GPS)
  3. Combined `prefer_seat` + `brt_only` / `waypoints` examples

Outputs:
  finetune/train_v3.jsonl  (~3,350 examples: all v1+v2 + ~700 new v3)
  finetune/val_v3.jsonl    (~345 examples: all v1+v2 val + ~80 new v3)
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

MOBILE_SYSTEM_PROMPT = (
    "You are an offline Jakarta transit guide (TransJakarta, Mikrotrans, MRT, LRT, KRL, KA Bandara). "
    "Always call find_route before answering. Keep exact stop names/qualifiers and prior origin/destination on follow-ups."
)

# Keep held-out evaluation pairs strictly disjoint from new v3 samples!
HELD_OUT_PAIRS = {
    ("tanjung duren", "pik 2"),
    ("tj duren", "pik 2"),
    ("halte layur", "pik 2"),
    ("layur", "pik 2"),
    ("petamburan", "pik 2"),
    ("senayan", "pik 2"),
    ("blok m", "pik 2"),
    ("pik 2", "kemang"),
    ("pik 2", "manggarai"),
    ("pluit 1", "mayestik"),
    ("pulo gadung", "bandara soekarno hatta"),
    ("blok m", "stasiun manggarai"),
}

ID_SEAT_SINGLE = [
    "dari {o} ke {d} biar dapet duduk",
    "dari {o} ke {d} pengen dapet kursi, gapapa agak lama",
    "dari {o} mau ke {d}, mending transit lebih awal biar ga berdiri",
    "gw di {o} mau ke {d}, cari yang bisa duduk walau muter dikit",
    "dari {o} ke {d} transit di halte awal aja biar dapet tempat duduk",
    "posisi di {o} mau ke {d}, korbankan waktu dikit gapapa asal dapet duduk",
    "dari {o} ke {d}, lebih baik naik dari ujung/awal biar ada kursi kosong",
    "dr {o} ke {d} biar bisa duduk dong, macet dikit gapapa",
    "aku dari {o} mau ke {d}, cari rute yg peluang dapet duduk lebih gede",
    "dari {o} ke {d} jangan yang penuh, pindah halte lebih deket awal rute aja",
    "mau ke {d} dari {o} tapi pengen dapet duduk di bus utamanya",
    "rute dari {o} ke {d} prioritas dapet tempat duduk",
    "dari {o} ke {d} yg kemungkinan duduknya lebih besar",
    "kalo dari {o} ke {d} mau duduk di bus, transitnya di mana ya?",
]

EN_SEAT_SINGLE = [
    "from {o} to {d}, prefer earlier transfer stop for a better chance to get a seat",
    "from {o} to {d}, don't mind taking longer if I can get a seat",
    "i am from {o}, about to go to {d}, want to transfer closer to start for a seat",
    "from {o} to {d}, board closer to the bus origin so I can sit",
    "how to go from {o} to {d} with a higher chance of getting a seat?",
    "route from {o} to {d}, sacrifice some time to get a seat",
    "I'm at {o} heading to {d}, prefer an empty bus / earlier boarding stop for a seat",
    "from {o} to {d} seat first please",
    "going from {o} to {d}, rather transfer closer to terminus so I don't have to stand",
]

ID_SEAT_GPS = [
    "mau ke {d} biar dapet duduk",
    "ke {d} yang bisa duduk dong, gapapa agak lama",
    "mau ke {d} transit di halte awal aja biar dapet kursi",
    "ke {d}, mending muter dikit asal ga berdiri",
    "rute ke {d} biar peluang dapet duduknya gede",
]

EN_SEAT_GPS = [
    "go to {d}, prefer seat even if longer",
    "take me to {d}, transfer earlier for a better chance to get a seat",
    "i want to go to {d} and get a seat, don't mind sacrificing time",
    "route to {d} boarding closer to the bus start",
]

ID_SEAT_FOLLOWUP = [
    "kalo biar dapet duduk gimana?",
    "yang bisa dapet kursi dong, gapapa agak lama",
    "mending transit lebih awal biar dapet duduk",
    "cari yang peluang dapet tempat duduk lebih gede dong",
    "bisa transit lebih deket ujung/awal rute biar ga berdiri?",
]

EN_SEAT_FOLLOWUP = [
    "what if I want a better chance to get a seat?",
    "earlier transfer stop so I can sit?",
    "can I sacrifice some time to board closer to the start for a seat?",
    "seat first option please",
]

ID_CASUAL_COMMUTER = [
    "gw lagi di {o}, mau cabut ke {d} naik apa?",
    "posisi sekarang di {o}, rencana mau ke {d}, naik tj nomor berapa ya?",
    "aku dr {o} mau menuju {d}, ada bus apa aja?",
    "dari {o} ke {d} mending naik bus apa?",
    "kalo dari {o} pengen ke {d} lewat mana ya?",
    "bos, dari {o} ke {d} naik apa paling enak?",
    "dari {o} mau ke daerah {d}",
    "lagi kejebak di {o}, mau pulang ke {d}",
]

EN_CASUAL_COMMUTER = [
    "i am from {o}, about to go to {d}",
    "currently at {o}, what bus should I take to {d}?",
    "stranded near {o}, need to get to {d}",
    "heading from {o} over to {d}, which routes can I take?",
    "how do I get from {o} to {d} by bus or train?",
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


def is_held_out_pair(o: str, d: str) -> bool:
    ol, dl = o.lower().strip(), d.lower().strip()
    if (ol, dl) in HELD_OUT_PAIRS or (dl, ol) in HELD_OUT_PAIRS:
        return True
    if "tanjung duren" in ol and "pik" in dl:
        return True
    if "layur" in ol and "pik" in dl:
        return True
    return False


def inject_light_typo(name: str, rng: random.Random) -> str:
    """Create a realistic 1-char typo (drop/swap) on a multi-letter word without breaking numbers."""
    words = name.split()
    cands = [i for i, w in enumerate(words) if len(w) >= 5 and w.isalpha()]
    if not cands:
        return name
    idx = rng.choice(cands)
    w = words[idx]
    pos = rng.randint(1, len(w) - 2)
    if rng.random() < 0.5:
        # drop 1 char
        w2 = w[:pos] + w[pos + 1:]
    else:
        # swap adjacent chars
        w2 = w[:pos] + w[pos + 1] + w[pos] + w[pos + 2:]
    words[idx] = w2
    return " ".join(words)


def main() -> None:
    rng = random.Random(202603)
    v2_train_path = FINETUNE_DIR / "train_v2.jsonl"
    v2_val_path = FINETUNE_DIR / "val_v2.jsonl"
    assert v2_train_path.exists() and v2_val_path.exists(), "v2 train/val jsonl missing!"

    v2_train = [json.loads(line) for line in v2_train_path.open("r", encoding="utf-8") if line.strip()]
    v2_val = [json.loads(line) for line in v2_val_path.open("r", encoding="utf-8") if line.strip()]
    print(f"Loaded v1+v2 dataset: {len(v2_train)} train + {len(v2_val)} val (100% preserved)")

    router = TJRouter(DEFAULT_DB)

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

    def add_single_sample(cat: str, lang: str, sys_prompt: str, user_txt: str, args: dict, split_key: str) -> None:
        seat_tag = " [Seat First]" if args.get("prefer_seat") else ""
        tool_resp = {
            "status": "ok",
            "origin": args["origin"],
            "destination": args["destination"],
            "prefer_seat": bool(args.get("prefer_seat", False)),
        }
        asst_reply = (
            f"Berikut rute dari {args['origin']} ke {args['destination']}{seat_tag}."
            if lang == "id"
            else f"Here is the route from {args['origin']} to {args['destination']}{seat_tag}."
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

    # 1. 300 single-turn prefer_seat examples (65% ID, 35% EN; 60% mobile prompt, 40% full prompt)
    count = 0
    while count < 300:
        o, d = pick_distinct(2)
        if is_held_out_pair(o, d):
            continue
        lang = "id" if rng.random() < 0.65 else "en"
        tmpl = rng.choice(ID_SEAT_SINGLE if lang == "id" else EN_SEAT_SINGLE)
        user_txt = tmpl.format(o=o, d=d)
        sys_p = MOBILE_SYSTEM_PROMPT if (count % 5 < 3) else SYSTEM_PROMPT
        args = {"origin": o, "destination": d, "prefer_seat": True}
        add_single_sample("seat_single", lang, sys_p, user_txt, args, f"ss:{o.lower()}|{d.lower()}")
        count += 1

    # 2. 120 GPS-origin prefer_seat examples (exact mobile prompt format!)
    count = 0
    while count < 120:
        o, d = pick_distinct(2)
        if is_held_out_pair(o, d):
            continue
        lang = "id" if rng.random() < 0.65 else "en"
        tmpl = rng.choice(ID_SEAT_GPS if lang == "id" else EN_SEAT_GPS)
        user_txt = tmpl.format(d=d)
        sys_p = f'{MOBILE_SYSTEM_PROMPT}\nUser GPS nearest stop: "{o}".'
        args = {"origin": o, "destination": d, "prefer_seat": True}
        add_single_sample("seat_gps", lang, sys_p, user_txt, args, f"sg:{o.lower()}|{d.lower()}")
        count += 1

    # 3. 120 multi-turn follow-up prefer_seat examples (Turn 1 normal -> Turn 2 seat first!)
    count = 0
    while count < 120:
        o, d = pick_distinct(2)
        if is_held_out_pair(o, d):
            continue
        lang = "id" if rng.random() < 0.65 else "en"
        sys_p = MOBILE_SYSTEM_PROMPT if (count % 2 == 0) else SYSTEM_PROMPT
        q1 = f"dari {o} ke {d}" if lang == "id" else f"from {o} to {d}"
        q2 = rng.choice(ID_SEAT_FOLLOWUP if lang == "id" else EN_SEAT_FOLLOWUP)
        msgs = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": q1},
            make_tool_call_msg("find_route", {"origin": o, "destination": d}, "call_1"),
            {"role": "tool", "content": json.dumps({"status": "ok", "origin": o, "destination": d}, ensure_ascii=False)},
            {
                "role": "assistant",
                "content": f"Berikut rute dari {o} ke {d}." if lang == "id" else f"Here is the route from {o} to {d}.",
            },
            {"role": "user", "content": q2},
            make_tool_call_msg("find_route", {"origin": o, "destination": d, "prefer_seat": True}, "call_2"),
            {
                "role": "tool",
                "content": json.dumps({"status": "ok", "origin": o, "destination": d, "prefer_seat": True}, ensure_ascii=False),
            },
            {
                "role": "assistant",
                "content": (
                    f"Berikut rute dari {o} ke {d} [Seat First]."
                    if lang == "id"
                    else f"Here is the route from {o} to {d} [Seat First]."
                ),
            },
        ]
        new_samples.append({
            "category": "seat_followup",
            "lang": lang,
            "split_key": f"sf:{o.lower()}|{d.lower()}",
            "messages": msgs,
        })
        count += 1

    # 4. 160 casual Jakarta commuter phrasing & light typo tolerance (strengthens single-route accuracy!)
    count = 0
    while count < 160:
        o, d = pick_distinct(2)
        if is_held_out_pair(o, d):
            continue
        lang = "id" if rng.random() < 0.65 else "en"
        tmpl = rng.choice(ID_CASUAL_COMMUTER if lang == "id" else EN_CASUAL_COMMUTER)
        o_txt = inject_light_typo(o, rng) if (count % 3 == 0) else o
        d_txt = inject_light_typo(d, rng) if (count % 3 == 1) else d
        user_txt = tmpl.format(o=o_txt, d=d_txt)
        sys_p = MOBILE_SYSTEM_PROMPT if (count % 2 == 0) else SYSTEM_PROMPT
        # Keep the exact text the user typed (router's fuzzy/typo matcher handles it cleanly!)
        args = {"origin": o_txt, "destination": d_txt}
        add_single_sample("casual_typo", lang, sys_p, user_txt, args, f"ct:{o.lower()}|{d.lower()}")
        count += 1

    # 5. 80 combined prefer_seat + brt_only OR prefer_seat + multi-stop
    count = 0
    while count < 80:
        if count < 40:
            o, d = pick_distinct(2)
            if is_held_out_pair(o, d):
                continue
            lang = "id" if rng.random() < 0.65 else "en"
            user_txt = (
                f"dari {o} ke {d} naik BRT aja biar dapet duduk"
                if lang == "id"
                else f"from {o} to {d} BRT only and prefer earlier stop for a seat"
            )
            args = {"origin": o, "destination": d, "brt_only": True, "prefer_seat": True}
            add_single_sample("seat_brt", lang, MOBILE_SYSTEM_PROMPT, user_txt, args, f"sb:{o.lower()}|{d.lower()}")
        else:
            o, w1, d = pick_distinct(3)
            if is_held_out_pair(o, d) or is_held_out_pair(w1, d):
                continue
            lang = "id" if rng.random() < 0.65 else "en"
            user_txt = (
                f"dari {o} mampir {w1} terus ke {d}, cari yang bisa dapet duduk ya"
                if lang == "id"
                else f"from {o} stop by {w1} then to {d}, prefer seat even if longer"
            )
            args = {"origin": o, "destination": d, "waypoints": w1, "prefer_seat": True}
            add_single_sample("seat_multi", lang, MOBILE_SYSTEM_PROMPT, user_txt, args, f"sm:{o.lower()}|{w1.lower()}|{d.lower()}")
        count += 1

    # Disjoint 90/10 split for new v3 samples
    rng.shuffle(new_samples)
    val_cut = int(len(new_samples) * 0.10)
    v3_new_val = new_samples[:val_cut]
    v3_new_train = new_samples[val_cut:]

    train_all = v2_train + v3_new_train
    val_all = v2_val + v3_new_val
    rng.shuffle(train_all)

    train_out = FINETUNE_DIR / "train_v3.jsonl"
    val_out = FINETUNE_DIR / "val_v3.jsonl"
    with train_out.open("w", encoding="utf-8") as f:
        for row in train_all:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with val_out.open("w", encoding="utf-8") as f:
        for row in val_all:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\nWrote {train_out} ({len(train_all)} rows) and {val_out} ({len(val_all)} rows)")
    print("Train categories:", Counter(r.get("category", "v1") for r in train_all))
    print("Val categories:  ", Counter(r.get("category", "v1") for r in val_all))


if __name__ == "__main__":
    main()
