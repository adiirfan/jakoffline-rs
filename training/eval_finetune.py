#!/usr/bin/env python3
"""Head-to-head evaluation: Base Qwen3.5-0.8B (Q8_0, Q4_0) vs Fine-tuned (Q8_0, Q4_K_M).

Runs with tool_choice='auto' (force_first_tool=False) so tool selection accuracy
is measured honestly without forcing tool calls.
"""

import argparse
import re
import time
from pathlib import Path

from assistant import (
    FINETUNED_Q4,
    FINETUNED_Q8,
    MODEL_Q4,
    MODEL_Q8,
    LlamaServerManager,
    TJAssistant,
)
from router import DEFAULT_DB, TJRouter

BAD_PATTERNS = [
    r"\bnikah\b",
    r"\bnaklik\b",
    r"\bterlalu dari\b",
    r"\bangkat ke\b",
    r"\bbahaya:",
    r"\bbukit bintang\b",
    r"\bplumpang\b",
    r"\bstopped after max tool\b",
]

EN_MARKERS = {"from", "take", "walk", "minutes", "fare", "transfer", "stops", "nearest", "corridor", "hours", "sorry", "route"}
ID_MARKERS = {"dari", "naik", "jalan", "menit", "tarif", "transit", "turun", "terdekat", "halte", "jam", "maaf", "rute", "arah", "tidak", "yang"}

CASES = [
    {
        "id": "gi_blokm_id",
        "lang": "id",
        "time": "10:00",
        "prompt": "gw nyasar di deket GI, mau ke blok m square naik tj apa?",
        "expect_tool": "find_route",
        "expect_status": "ok",
    },
    {
        "id": "gi_cp_alias_id",
        "lang": "id",
        "time": "10:00",
        "prompt": "dari GI ke CP naik busway apa ya?",
        "expect_tool": "find_route",
        "expect_status": "ok",
    },
    {
        "id": "kota_tua_ragunan_en",
        "lang": "en",
        "time": "10:00",
        "prompt": "How do I get from Kota Tua to Ragunan using TransJakarta?",
        "expect_tool": "find_route",
        "expect_status": "ok",
    },
    {
        "id": "pluit_brt_pik_id",
        "lang": "id",
        "time": "10:00",
        "prompt": "dari Halte Pluit BRT mau ke PIK naik apa?",
        "expect_tool": "find_route",
        "expect_status": "ok",
    },
    {
        "id": "pluit1_mayestik_id",
        "lang": "id",
        "time": "10:00",
        "prompt": "gw di Pluit 1 non BRT mau ke Halte Mayestik BRT naik apa?",
        "expect_tool": "find_route",
        "expect_status": "ok",
    },
    {
        "id": "aeon_binus_4leg_id",
        "lang": "id",
        "time": "10:00",
        "prompt": "dari AEON Mall JGC ke Binus Anggrek naik JakLingko sama TransJakarta gimana?",
        "expect_tool": "find_route",
        "expect_status": "ok",
    },
    {
        "id": "kcic_halim_day_id",
        "lang": "id",
        "time": "10:00",
        "prompt": "dari Stasiun KCIC Halim ke Blok M naik TJ gimana?",
        "expect_tool": "find_route",
        "expect_status": "ok",
    },
    {
        "id": "kcic_halim_night_id",
        "lang": "id",
        "time": "22:48",
        "prompt": "dari Stasiun KCIC Halim ke Blok M naik TJ gimana?",
        "expect_tool": "find_route",
        "expect_status": "no_route",
    },
    {
        "id": "bundaran_hi_night_id",
        "lang": "id",
        "time": "10:00",
        "prompt": "jam 11 malem dari bundaran hi ke blok m masih ada busway ga?",
        "expect_tool": "find_route",
        "expect_status": "ok",
        "expect_time_prefix": "23",
    },
    {
        "id": "scbd_nearest_id",
        "lang": "id",
        "time": "10:00",
        "prompt": "halte tj paling deket dari SCBD apa ya?",
        "expect_tool": "nearest_stops",
        "expect_status": "ok",
    },
    {
        "id": "mayestik_compare_id",
        "lang": "id",
        "time": "10:00",
        "prompt": "bedanya halte Mayestik sama Mayestik 1 apa ya? rute terdekatnya apa?",
        "expect_tool": "nearest_stops",
        "expect_status": "ok",
    },
    {
        "id": "kuningan_ambig_id",
        "lang": "id",
        "time": "10:00",
        "prompt": "dari Kuningan ke Monas naik TJ apa?",
        "expect_tool": "find_route",
        "expect_status": "ambiguous",
    },
    {
        "id": "route_info_6b_en",
        "lang": "en",
        "time": "10:00",
        "prompt": "What stops does TransJakarta corridor 6B serve and what are its hours?",
        "expect_tool": "route_info",
        "expect_status": "ok",
    },
    {
        "id": "bekasi_scbd_krl_mrt_id",
        "lang": "id",
        "time": "10:00",
        "prompt": "dari Stasiun Bekasi ke SCBD naik KRL sama MRT gimana?",
        "expect_tool": "find_route",
        "expect_status": "ok",
    },
    {
        "id": "gi_lebak_bulus_mrt_en",
        "lang": "en",
        "time": "10:00",
        "prompt": "How do I get from Grand Indonesia to Lebak Bulus by MRT or bus?",
        "expect_tool": "find_route",
        "expect_status": "ok",
    },
]


def check_lang_match(reply: str, target_lang: str) -> bool:
    words = set(re.findall(r"[a-z]+", reply.lower()))
    en_score = len(words & EN_MARKERS)
    id_score = len(words & ID_MARKERS)
    if target_lang == "en":
        return en_score >= id_score and en_score >= 2
    return id_score >= en_score and id_score >= 1


def check_leg_coverage(case: dict, out: dict) -> tuple[bool, list[str]]:
    if not out["tool_calls"]:
        return False, ["no_tool"]
    res = out["tool_calls"][0]["result"]
    reply = out["reply"]
    missing = []
    if case["expect_tool"] == "find_route" and res.get("status") == "ok":
        opt0 = (res.get("options") or [{}])[0]
        for lg in opt0.get("legs", []):
            if lg["route"].lower() not in reply.lower():
                missing.append(f"route:{lg['route']}")
    elif case["expect_tool"] == "find_route" and res.get("status") == "ambiguous":
        cands = res.get("detail", res).get("candidates", [])
        if not any(c.lower() in reply.lower() for c in cands[:3]):
            missing.append("candidates")
    elif case["expect_tool"] == "nearest_stops" and res.get("status") == "ok":
        stops = res.get("nearest_stops", [])
        if stops and stops[0]["stop_name"].lower() not in reply.lower():
            missing.append(f"stop:{stops[0]['stop_name']}")
    elif case["expect_tool"] == "route_info" and res.get("status") == "ok":
        if str(res.get("route", "")).lower() not in reply.lower():
            missing.append(f"route:{res.get('route')}")
    return len(missing) == 0, missing


MULTI_TURN_CASES = [
    {
        "id": "mt_pik2_halim_manggarai_en",
        "lang": "en",
        "time": "10:00",
        "turns": [
            ("i am on shelter pik 2, how do i go to bandara halim perdanakusuma?", "ok", "pik 2", "bandara halim"),
            ("how about going to manggarai?", "ok", "pik 2", "manggarai"),
            ("and how about going back?", "ok", "manggarai", "pik 2"),
        ],
    },
    {
        "id": "mt_gi_change_dest_chain_id",
        "lang": "id",
        "time": "10:00",
        "turns": [
            ("dari Grand Indonesia ke Blok M Square naik tj apa?", "ok", "grand indonesia", "blok m"),
            ("kalo ke Kota Tua gimana?", "ok", "grand indonesia", "kota tua"),
            ("terus dari situ ke Ragunan naik apa?", "ok", "kota tua", "ragunan"),
        ],
    },
    {
        "id": "mt_change_origin_id",
        "lang": "id",
        "time": "10:00",
        "turns": [
            ("dari Monas ke Ragunan naik busway apa?", "ok", "monas", "ragunan"),
            ("kalo berangkat dari Blok M gimana?", "ok", "blok m", "ragunan"),
        ],
    },
    {
        "id": "mt_ambig_clarify_change_en",
        "lang": "en",
        "time": "10:00",
        "turns": [
            ("I'm at Monas, how do I go to Kuningan?", "ambiguous", None, None),
            ("Kuningan Madya", "ok", "monas", "kuningan madya"),
            ("what about going to Central Park instead?", "ok", "monas", "central park"),
        ],
    },
]


def evaluate_multiturn(api_url: str, router: TJRouter) -> tuple[int, int]:
    passed = 0
    total = 0
    for mc in MULTI_TURN_CASES:
        agent = TJAssistant(router, api_url, default_time=mc["time"], debug=False, force_first_tool=False)
        hist = None
        for ti, (prompt, exp_status, exp_o, exp_d) in enumerate(mc["turns"], start=1):
            total += 1
            out = agent.ask(prompt, history=hist)
            hist = out["history"]
            tcs = out["tool_calls"]
            ok = False
            got = "no_tool"
            if tcs and tcs[0]["name"] == "find_route":
                res = tcs[0]["result"]
                st = res.get("status")
                ro = str(res.get("origin", "")).lower()
                rd = str(res.get("destination", "")).lower()
                got = f"{st}: {res.get('origin')} -> {res.get('destination')}"
                if st == exp_status:
                    if exp_status != "ok":
                        ok = True
                    else:
                        ok = (exp_o in ro) and (exp_d in rd) and (ro != rd)
            passed += int(ok)
            mark = "OK" if ok else "XX"
            print(f"  [{mark}] {mc['id']} T{ti} ({out['llm_ms']:.0f}ms) -> {got}")
    return passed, total


def evaluate_model(label: str, model_path: Path, router: TJRouter) -> dict:
    print(f"\n================ {label} ({model_path.name}) ================")
    server = LlamaServerManager(model_path, port=8089, cpu=False)
    try:
        api_url = server.start()
        tool_ok = 0
        cov_ok = 0
        lang_ok = 0
        clean_ok = 0
        total_ms = 0.0
        details = []

        for c in CASES:
            agent = TJAssistant(router, api_url, default_time=c["time"], debug=False, force_first_tool=False)
            out = agent.ask(c["prompt"])
            total_ms += out["llm_ms"]
            tcs = out["tool_calls"]

            t_pass = (
                bool(tcs)
                and tcs[0]["name"] == c["expect_tool"]
                and tcs[0]["result"].get("status") == c["expect_status"]
            )
            if t_pass and c.get("expect_time_prefix"):
                t_pass = str(tcs[0]["args"].get("time", "")).startswith(c["expect_time_prefix"])

            c_pass, missing = check_leg_coverage(c, out)
            l_pass = check_lang_match(out["reply"], c["lang"])
            bad_hits = [p for p in BAD_PATTERNS if re.search(p, out["reply"], re.IGNORECASE)]
            cl_pass = len(bad_hits) == 0 and bool(out["reply"].strip())

            tool_ok += int(t_pass)
            cov_ok += int(c_pass)
            lang_ok += int(l_pass)
            clean_ok += int(cl_pass)
            mark = "OK" if (t_pass and c_pass and l_pass and cl_pass) else "XX"
            print(
                f"  [{mark}] {c['id']:22s} tool={int(t_pass)} cov={int(c_pass)} lang={int(l_pass)} clean={int(cl_pass)} "
                f"({out['llm_ms']:.0f}ms)"
                + (f" miss={missing}" if missing else "")
                + (f" bad={bad_hits}" if bad_hits else "")
            )
            details.append({"id": c["id"], "reply": out["reply"], "tool_calls": tcs, "ok": mark == "OK"})

        mt_ok, mt_n = evaluate_multiturn(api_url, router)
        n = len(CASES)
        return {
            "label": label,
            "file": model_path.name,
            "size_mb": round(model_path.stat().st_size / 1024**2, 0),
            "tool": f"{tool_ok}/{n}",
            "cov": f"{cov_ok}/{n}",
            "lang": f"{lang_ok}/{n}",
            "clean": f"{clean_ok}/{n}",
            "mt": f"{mt_ok}/{mt_n}",
            "avg_ms": round(total_ms / n, 0),
            "details": details,
        }
    finally:
        server.stop()
        time.sleep(0.5)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ft-only", action="store_true")
    args = parser.parse_args()
    router = TJRouter(DEFAULT_DB)
    models = [
        ("FT Q8_0", FINETUNED_Q8),
        ("FT Q4_K_M", FINETUNED_Q4),
    ] if args.ft_only else [
        ("Base Q8_0", MODEL_Q8),
        ("Base Q4_0", MODEL_Q4),
        ("FT Q8_0", FINETUNED_Q8),
        ("FT Q4_K_M", FINETUNED_Q4),
    ]
    rows = []
    for label, path in models:
        if not path.exists():
            print(f"SKIP {label}: {path} not found")
            continue
        rows.append(evaluate_model(label, path, router))

    print("\n\n=== HEAD-TO-HEAD SUMMARY (tool_choice='auto', 13 single + 11 multi-turn) ===")
    print(f"{'Model':12s} {'Size':>7s} {'ToolAcc':>9s} {'LegCov':>8s} {'LangOK':>8s} {'Clean':>8s} {'MultiT':>8s} {'AvgLLM':>8s}")
    for r in rows:
        print(
            f"{r['label']:12s} {int(r['size_mb']):>5d}MB {r['tool']:>9s} {r['cov']:>8s} {r['lang']:>8s} {r['clean']:>8s} {r['mt']:>8s} {int(r['avg_ms']):>6d}ms"
        )

    ft_q4 = next((r for r in rows if r["label"] == "FT Q4_K_M"), None)
    if ft_q4:
        print("\n=== SAMPLE FT Q4_K_M REPLIES ===")
        for cid in ("gi_blokm_id", "aeon_binus_4leg_id", "pluit_brt_pik_id", "mayestik_compare_id", "kcic_halim_night_id"):
            d = next((x for x in ft_q4["details"] if x["id"] == cid), None)
            if d:
                print(f"\n--- {cid} ---")
                print(d["reply"])


if __name__ == "__main__":
    main()
