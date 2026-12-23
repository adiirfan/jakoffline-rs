#!/usr/bin/env python3
"""Deterministic router tests + live end-to-end Qwen3.5-0.8B hybrid tests."""

import json
import sys
import time
from pathlib import Path

from assistant import MODEL_Q8, LlamaServerManager, TJAssistant
from router import DEFAULT_DB, TJRouter


def test_router(router: TJRouter) -> bool:
    print("=== 1. DETERMINISTIC ROUTER TESTS ===")
    failures = []

    def check(label: str, cond: bool, detail: str):
        mark = "PASS" if cond else "FAIL"
        print(f"  [{mark}] {label}: {detail}")
        if not cond:
            failures.append(f"{label}: {detail}")

    # 1. GI -> Blok M Square (10:00)
    r = router.find_route("Grand Indonesia", "Blok M Square", time_str="10:00", day="mon")
    opt0 = r.get("options", [{}])[0] if r.get("options") else {}
    legs0 = opt0.get("legs", [])
    check(
        "Grand Indonesia -> Blok M Square (10:00)",
        r["status"] == "ok" and opt0.get("transfers") == 0 and any(l["route"] == "1" for l in legs0),
        f"status={r['status']} opt0={legs0} ms={r.get('elapsed_ms')}",
    )

    # 2. Alias test: GI -> CP
    r2 = router.find_route("GI", "CP", time_str="10:00", day="mon")
    check(
        "GI -> CP (alias resolution)",
        r2["status"] == "ok" and len(r2.get("options", [])) >= 1,
        f"status={r2['status']} orig={r2.get('origin')} dest={r2.get('destination')} "
        f"legs={[(l['route'], l['board_stop'], l['alight_stop']) for l in r2.get('options', [{}])[0].get('legs', [])]} ms={r2.get('elapsed_ms')}",
    )

    # 3. Multi-hop: Kota Tua -> Ragunan
    r3 = router.find_route("Kota Tua", "Ragunan", time_str="10:00", day="mon")
    legs3 = r3.get("options", [{}])[0].get("legs", []) if r3.get("options") else []
    check(
        "Kota Tua -> Ragunan (10:00)",
        r3["status"] == "ok" and len(legs3) >= 1,
        f"status={r3['status']} transfers={r3.get('options', [{}])[0].get('transfers')} "
        f"legs={[(l['route'], l['board_stop'], l['alight_stop']) for l in legs3]} ms={r3.get('elapsed_ms')}",
    )

    # 4. Hub/skybridge: Blok M -> Grogol
    r4 = router.find_route("Blok M", "Grogol", time_str="10:00", day="mon")
    legs4 = r4.get("options", [{}])[0].get("legs", []) if r4.get("options") else []
    check(
        "Blok M -> Grogol (10:00)",
        r4["status"] == "ok" and len(legs4) >= 1,
        f"status={r4['status']} transfers={r4.get('options', [{}])[0].get('transfers')} "
        f"legs={[(l['route'], l['board_stop'], l['alight_stop']) for l in legs4]} ms={r4.get('elapsed_ms')}",
    )

    # 5. Night/AMARI: Bundaran HI -> Blok M at 23:30
    r5 = router.find_route("Bundaran HI", "Blok M", time_str="23:30", day="mon")
    legs5 = r5.get("options", [{}])[0].get("legs", []) if r5.get("options") else []
    check(
        "Bundaran HI -> Blok M (23:30 night)",
        r5["status"] == "ok" and len(legs5) >= 1,
        f"status={r5['status']} legs={[(l['route'], l['headsign']) for l in legs5]} ms={r5.get('elapsed_ms')}",
    )

    # 6. Nearest stops
    n1 = router.nearest_stops("SCBD")
    n2 = router.nearest_stops("Gambir")
    check(
        "nearest_stops(SCBD)",
        n1["status"] == "ok" and len(n1.get("nearest_stops", [])) >= 3,
        f"top3={[(s['stop_name'], s['distance_m']) for s in n1.get('nearest_stops', [])[:3]]}",
    )
    check(
        "nearest_stops(Gambir)",
        n2["status"] == "ok" and len(n2.get("nearest_stops", [])) >= 3,
        f"top3={[(s['stop_name'], s['distance_m']) for s in n2.get('nearest_stops', [])[:3]]}",
    )

    # 7. Route info
    ri1 = router.route_info("1")
    ri9 = router.route_info("9")
    check(
        "route_info('1')",
        ri1["status"] == "ok" and ri1["route"] == "1" and len(ri1["directions"]) >= 1,
        f"name={ri1.get('name')} hours={ri1.get('operating_hours')} dirs={len(ri1.get('directions', []))}",
    )
    check(
        "route_info('9')",
        ri9["status"] == "ok" and ri9["route"] == "9" and len(ri9["directions"]) >= 1,
        f"name={ri9.get('name')} hours={ri9.get('operating_hours')} dirs={len(ri9.get('directions', []))}",
    )

    # 8. Unknown place
    u = router.resolve_place("Atlantis Wakanda 999")
    check("unknown place -> not_found", u["status"] == "not_found", f"status={u['status']}")

    # 9. Ambiguous check: Kuningan
    amb = router.resolve_place("Kuningan")
    check(
        "ambiguous check ('Kuningan')",
        amb["status"] == "ambiguous" and len(amb.get("candidates", [])) >= 2,
        f"status={amb['status']} candidates={amb.get('candidates')}",
    )

    print(f"Router tests done: {len(failures)} failures")
    return len(failures) == 0


def test_llm_e2e(router: TJRouter) -> bool:
    print("\n=== 2. LIVE HYBRID LLM E2E TESTS (Qwen3.5-0.8B-Q8_0) ===")
    server = LlamaServerManager(MODEL_Q8, port=8089, cpu=False)
    t_load = time.perf_counter()
    try:
        api_url = server.start()
        print(f"llama-server ready in {time.perf_counter() - t_load:.2f}s ({MODEL_Q8.name})")
        agent = TJAssistant(router, api_url, debug=True)

        cases = [
            (
                "casual_id_gi_blokm",
                "gw nyasar di deket GI, mau ke blok m square naik tj apa?",
                lambda out: (
                    any(tc["name"] == "find_route" for tc in out["tool_calls"])
                    and "1" in out["reply"]
                    and "blok m" in out["reply"].lower()
                ),
            ),
            (
                "en_kota_tua_ragunan",
                "How do I get from Kota Tua to Ragunan using TransJakarta?",
                lambda out: (
                    any(tc["name"] == "find_route" for tc in out["tool_calls"])
                    and "ragunan" in out["reply"].lower()
                ),
            ),
            (
                "nearest_scbd",
                "halte tj paling deket dari SCBD apa ya?",
                lambda out: (
                    any(tc["name"] in ("nearest_stops", "find_route") for tc in out["tool_calls"])
                    and len(out["tool_calls"]) >= 1
                    and out["tool_calls"][0]["result"].get("status") == "ok"
                ),
            ),
            (
                "night_bundaran_hi_blokm",
                "jam 11 malem dari bundaran hi ke blok m masih ada busway ga?",
                lambda out: (
                    any(
                        tc["name"] == "find_route" and str(tc["args"].get("time", "")).startswith("23")
                        for tc in out["tool_calls"]
                    )
                    and "blok m" in out["reply"].lower()
                ),
            ),
        ]

        failures = []
        for label, prompt, validator in cases:
            print(f"\n--- CASE: {label} ---")
            print(f"USER: {prompt}")
            out = agent.ask(prompt)
            print(f"BOT ({out['llm_ms']:.0f}ms llm, {out['router_ms']:.1f}ms router):\n{out['reply']}")
            ok = validator(out)
            mark = "PASS" if ok else "FAIL"
            print(f"[{mark}] {label}")
            if not ok:
                failures.append(label)

        print(f"\nLLM E2E tests done: {len(failures)} failures")
        return len(failures) == 0
    finally:
        server.stop()


def main() -> None:
    router = TJRouter(DEFAULT_DB)
    ok_r = test_router(router)
    ok_l = test_llm_e2e(router)
    sys.exit(0 if (ok_r and ok_l) else 1)


if __name__ == "__main__":
    main()
