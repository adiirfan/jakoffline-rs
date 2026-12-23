#!/usr/bin/env python3
"""Stress test suite: BRT vs non-BRT resolution, multi-modal JakLingko routing,
graph invariants, and live Qwen3.5-0.8B E2E tool calling."""

import sys
import time
from collections import defaultdict

from assistant import MODEL_Q8, LlamaServerManager, TJAssistant
from router import DEFAULT_DB, TJRouter, haversine_m


def build_route_stop_index(router: TJRouter) -> dict[str, set[str]]:
    """Map route short_name -> set of canonical stop names served by that route."""
    idx: dict[str, set[str]] = defaultdict(set)
    for s in router.stop_list:
        for rcode in s["routes"]:
            idx[rcode].add(s["name"])
    return idx


def validate_journey(
    router: TJRouter,
    route_stops: dict[str, set[str]],
    dest_res: dict,
    res: dict,
    label: str,
) -> list[str]:
    errs = []
    if res.get("elapsed_ms", 0) >= 100.0:
        errs.append(f"{label}: slow query {res.get('elapsed_ms')}ms (>=100ms)")
    stop_coords: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for s in router.stop_list:
        stop_coords[s["name"]].append((s["lat"], s["lon"]))

    for opt in res.get("options", []):
        legs = opt.get("legs", [])
        if not legs:
            continue
        seen_routes = set()
        for lg in legs:
            rcode = lg["route"]
            if rcode in seen_routes:
                errs.append(f"{label} opt{opt['option']}: duplicate route {rcode}")
            seen_routes.add(rcode)
            served = route_stops.get(rcode, set())
            if lg["board_stop"] not in served:
                errs.append(f"{label} opt{opt['option']}: board_stop {lg['board_stop']!r} not served by {rcode}")
            if lg["alight_stop"] not in served:
                errs.append(f"{label} opt{opt['option']}: alight_stop {lg['alight_stop']!r} not served by {rcode}")

        tds = opt.get("transfers_detail", [])
        if len(tds) != len(legs) - 1:
            errs.append(f"{label} opt{opt['option']}: transfers_detail len {len(tds)} != {len(legs)-1}")

        # Check trailing walk invariant (never silently drop final walk >30m)
        last_alight = legs[-1]["alight_stop"]
        we = opt.get("walk_end")
        if dest_res["status"] == "ok":
            dlat, dlon = dest_res["lat"], dest_res["lon"]
            min_d = min(
                (haversine_m(lat, lon, dlat, dlon) for lat, lon in stop_coords.get(last_alight, [])),
                default=0.0,
            )
            if last_alight != dest_res["matched_name"] and min_d > 30.0:
                if not we:
                    errs.append(
                        f"{label} opt{opt['option']}: missing walk_end from {last_alight!r} ({min_d:.0f}m from {dest_res['matched_name']!r})"
                    )
                elif we["from_stop"] != last_alight:
                    errs.append(
                        f"{label} opt{opt['option']}: walk_end.from_stop={we['from_stop']!r} != last alight {last_alight!r}"
                    )
            elif we and we["from_stop"] != last_alight:
                errs.append(
                    f"{label} opt{opt['option']}: walk_end.from_stop={we['from_stop']!r} != last alight {last_alight!r}"
                )
    return errs


def run_deterministic(router: TJRouter) -> bool:
    print("=== 1. BRT vs NON-BRT RESOLUTION TESTS ===")
    failures = []

    def check(label: str, cond: bool, detail: str):
        mark = "PASS" if cond else "FAIL"
        print(f"  [{mark}] {label}: {detail}")
        if not cond:
            failures.append(f"{label}: {detail}")

    resolve_expect = [
        ("Pluit", "Pluit", "brt_stop"),
        ("Pluit 1", "Pluit 1", "bus_stop"),
        ("Pluit BRT", "Pluit", "brt_stop"),
        ("Pluit non BRT", "Pluit 1", "bus_stop"),
        ("Mayestik", "Mayestik", "brt_stop"),
        ("Mayestik 1", "Mayestik 1", "bus_stop"),
        ("Mayestik 2", "Mayestik 2", "bus_stop"),
        ("Mayestik BRT", "Mayestik", "brt_stop"),
        ("Mayestik non BRT", "Mayestik 1", "bus_stop"),
        ("CSW 1", "CSW 1", "brt_stop"),
        ("CSW 2", "CSW 2", "brt_stop"),
        ("Grogol", "Grogol", "halte_alias"),
        ("Grogol Reformasi", "Grogol Reformasi", "brt_stop"),
        ("Dukuh Atas", "Dukuh Atas", "halte_alias"),
        ("Dukuh Atas 4", "Dukuh Atas 4", "bus_stop"),
        ("Blok M", "Blok M", "brt_stop"),
        ("Blok M Jalur 3", "Blok M Jalur 3", "bus_stop"),
    ]
    for q, exp_name, exp_kind in resolve_expect:
        res = router.resolve_place(q)
        ok = res["status"] == "ok" and res["matched_name"] == exp_name and res["matched_kind"] == exp_kind
        check(f"resolve({q!r})", ok, f"got ({res.get('status')}, {res.get('matched_name')}, {res.get('matched_kind')})")

    print("\n=== 2. NEAREST STOPS SIBLING TESTS ===")
    np_res = router.nearest_stops("Pluit")
    np_names = [(s["stop_name"], s["stop_type"], s["distance_m"]) for s in np_res.get("nearest_stops", [])]
    check(
        "nearest_stops('Pluit') includes BRT & Pluit 1",
        any(n == "Pluit" and t == "BRT" for n, t, _ in np_names)
        and any(n == "Pluit 1" and t == "non-BRT" for n, t, _ in np_names),
        f"{np_names[:4]}",
    )
    nm_res = router.nearest_stops("Mayestik")
    nm_names = [(s["stop_name"], s["stop_type"], s["distance_m"]) for s in nm_res.get("nearest_stops", [])]
    check(
        "nearest_stops('Mayestik') includes BRT, Mayestik 2 & Mayestik 1",
        any(n == "Mayestik" and t == "BRT" for n, t, _ in nm_names)
        and any(n == "Mayestik 2" and t == "non-BRT" for n, t, _ in nm_names)
        and any(n == "Mayestik 1" and t == "non-BRT" for n, t, _ in nm_names),
        f"{nm_names[:4]}",
    )

    print("\n=== 3. COMPLEX MULTI-MODAL ROUTING + INVARIANTS ===")
    route_stops = build_route_stop_index(router)
    cases = [
        ("Pluit", "PIK", "10:00", lambda r: r["options"][0]["legs"][0]["route"] == "1A" and r["options"][0]["transfers"] == 0 and r["options"][0]["est_total_min"] <= 60),
        ("Pluit 1", "PIK", "10:00", lambda r: r["options"][0]["legs"][0]["route"] == "1A" and r["options"][0]["walk_start"] is None),
        ("Pluit non BRT", "PIK", "10:00", lambda r: r["options"][0]["legs"][0]["route"] == "1A" and r["options"][0]["legs"][0]["board_stop"] == "Pluit 1"),
        ("Mayestik", "Blok M", "10:00", lambda r: r["options"][0]["transfers"] <= 1 and r["options"][0]["est_total_min"] <= 25),
        ("Mayestik 1", "Blok M", "10:00", lambda r: r["options"][0]["transfers"] == 0 and r["options"][0]["legs"][0]["board_stop"].startswith("Mayestik")),
        ("Mayestik non BRT", "Blok M", "10:00", lambda r: r["options"][0]["transfers"] == 0 and r["options"][0]["legs"][0]["board_stop_type"] == "non-BRT"),
        ("Pluit", "Mayestik", "10:00", lambda r: r["status"] == "ok"),
        ("Pluit 1", "Mayestik 1", "10:00", lambda r: r["status"] == "ok"),
        ("Pluit 1", "Mayestik", "10:00", lambda r: r["status"] == "ok"),
        ("AEON Mall", "Binus Anggrek", "10:00", lambda r: r["status"] == "ok" and len(r["options"][0]["legs"]) >= 3),
        ("Jembatan Pluit Karang Timur", "Agrowisata Cilangkap", "10:00", lambda r: r["status"] == "ok"),
        ("Jembatan Pluit Karang Timur", "Acacia Residence", "10:00", lambda r: r["status"] == "ok"),
        ("Binus Anggrek", "PIK", "10:00", lambda r: r["status"] == "ok" and any(l["route"] == "JAK.14" for l in r["options"][0]["legs"])),
        ("Binus Anggrek", "Ancol", "10:00", lambda r: r["status"] == "ok" and any(l["route"] == "JAK.14" for l in r["options"][0]["legs"])),
        ("Mall Kelapa Gading", "Mayestik", "10:00", lambda r: r["status"] == "ok"),
        ("Kemang Village", "Kota Tua", "10:00", lambda r: r["status"] == "ok"),
        ("Universitas Indonesia", "Grand Indonesia", "10:00", lambda r: r["status"] == "ok"),
        ("TMII", "Grand Indonesia", "10:00", lambda r: r["status"] == "ok" and ((r["options"][0]["walk_start"] or {}).get("walk_m", 0) <= 600)),
        ("Stasiun KCIC Halim", "Blok M", "10:00", lambda r: r["status"] == "ok" and r["options"][0]["legs"][0]["route"] == "7W"),
        ("Pluit 1", "Ragunan", "23:30", lambda r: r["status"] == "ok" and any(td["transfer_type"] == "skybridge_brt" for td in r["options"][0]["transfers_detail"])),
        ("Binus Anggrek", "Blok M", "23:30", lambda r: r["status"] == "ok" and any(td["transfer_type"] == "skybridge_brt" for td in r["options"][0]["transfers_detail"])),
    ]

    for o, d, t, pred in cases:
        dest_res = router.resolve_place(d)
        res = router.find_route(o, d, time_str=t, day="mon")
        label = f"{o} -> {d} ({t})"
        if res["status"] != "ok":
            check(label, False, f"status={res['status']} detail={res}")
            continue
        inv_errs = validate_journey(router, route_stops, dest_res, res, label)
        opt0 = res["options"][0]
        pred_ok = pred(res)
        ok = pred_ok and not inv_errs
        legs_str = " => ".join(
            f"{l['route']}({l['category'][:3]}:{l['board_stop']}[{l['board_stop_type']}]->{l['alight_stop']}[{l['alight_stop_type']}])"
            for l in opt0["legs"]
        )
        tds_str = [(td["transfer_type"], td["walk_m"]) for td in opt0["transfers_detail"]]
        ws_str = f"{opt0['walk_start']['walk_m']}m->{opt0['walk_start']['to_stop']}" if opt0.get("walk_start") else "0m"
        we_str = f"{opt0['walk_end']['from_stop']}->{opt0['walk_end']['walk_m']}m" if opt0.get("walk_end") else "0m"
        detail = (
            f"[{res['elapsed_ms']}ms] {opt0['transfers']}tr {opt0['est_total_min']}m Rp{opt0['est_fare_idr']} "
            f"ws=({ws_str}) {legs_str} td={tds_str} we=({we_str})"
        )
        if opt0.get("fare_note"):
            detail += f" note={opt0['fare_note']!r}"
        if inv_errs:
            detail += f" INV_ERR={inv_errs}"
        check(label, ok, detail)

    print(f"\nDeterministic stress tests done: {len(failures)} failures")
    return len(failures) == 0


def run_llm_e2e(router: TJRouter) -> bool:
    print("\n=== 4. LIVE HYBRID LLM MULTI-MODAL STRESS TESTS (Qwen3.5-0.8B-Q8_0) ===")
    server = LlamaServerManager(MODEL_Q8, port=8089, cpu=False)
    t_load = time.perf_counter()
    try:
        api_url = server.start()
        print(f"llama-server ready in {time.perf_counter() - t_load:.2f}s ({MODEL_Q8.name})")
        agent_day = TJAssistant(router, api_url, default_time="10:00", debug=True)
        agent_night = TJAssistant(router, api_url, default_time="22:48", debug=True)

        cases = [
            (
                "pluit1_nonbrt_to_mayestik_brt",
                agent_day,
                "gw di Pluit 1 non BRT mau ke Halte Mayestik BRT naik apa?",
                lambda out: (
                    any(tc["name"] == "find_route" for tc in out["tool_calls"])
                    and out["tool_calls"][0]["result"].get("status") == "ok"
                    and "mayestik" in out["reply"].lower()
                ),
            ),
            (
                "pluit_brt_to_pik",
                agent_day,
                "dari Halte Pluit BRT mau ke PIK naik apa?",
                lambda out: (
                    any(tc["name"] == "find_route" for tc in out["tool_calls"])
                    and out["tool_calls"][0]["result"].get("status") == "ok"
                    and "1a" in out["reply"].lower()
                ),
            ),
            (
                "aeon_jgc_to_binus_jaklingko",
                agent_day,
                "dari AEON Mall JGC ke Binus Anggrek naik JakLingko sama TransJakarta gimana?",
                lambda out: (
                    any(tc["name"] == "find_route" for tc in out["tool_calls"])
                    and out["tool_calls"][0]["result"].get("status") == "ok"
                    and "jak.110a" in out["reply"].lower()
                ),
            ),
            (
                "mayestik_vs_mayestik1",
                agent_day,
                "bedanya halte Mayestik sama Mayestik 1 apa ya? rute terdekatnya apa?",
                lambda out: (
                    any(tc["name"] == "nearest_stops" for tc in out["tool_calls"])
                    and out["tool_calls"][0]["result"].get("status") == "ok"
                    and "mayestik" in out["reply"].lower()
                    and "plumpang" not in out["reply"].lower()
                    and "tanjung priok" not in out["reply"].lower()
                ),
            ),
            (
                "kcic_halim_to_blokm",
                agent_day,
                "dari Stasiun KCIC Halim ke Blok M naik TJ gimana?",
                lambda out: (
                    any(tc["name"] == "find_route" for tc in out["tool_calls"])
                    and out["tool_calls"][0]["result"].get("status") == "ok"
                    and "7w" in out["reply"].lower()
                ),
            ),
            (
                "kcic_halim_night_no_route",
                agent_night,
                "dari Stasiun KCIC Halim ke Blok M naik TJ gimana?",
                lambda out: (
                    any(tc["name"] == "find_route" for tc in out["tool_calls"])
                    and out["tool_calls"][0]["result"].get("status") == "no_route"
                    and len(out["tool_calls"]) == 1
                    and "stopped" not in out["reply"].lower()
                ),
            ),
        ]

        failures = []
        for label, agent, prompt, validator in cases:
            print(f"\n--- CASE: {label} ---")
            print(f"USER: {prompt}")
            out = agent.ask(prompt)
            print(f"BOT ({out['llm_ms']:.0f}ms llm, {out['router_ms']:.1f}ms router):\n{out['reply']}")
            ok = validator(out)
            mark = "PASS" if ok else "FAIL"
            print(f"[{mark}] {label}")
            if not ok:
                failures.append(label)

        print(f"\nLLM E2E stress tests done: {len(failures)} failures")
        return len(failures) == 0
    finally:
        server.stop()


def main() -> None:
    router = TJRouter(DEFAULT_DB)
    ok_d = run_deterministic(router)
    ok_l = run_llm_e2e(router)
    sys.exit(0 if (ok_d and ok_l) else 1)


if __name__ == "__main__":
    main()
