#!/usr/bin/env python3
"""Hybrid Offline TransJakarta Assistant using local llama-server + Qwen3.5-0.8B."""

import argparse
import atexit
import http.client
import json
import re
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

from router import DEFAULT_DB, TJRouter

MODEL_DIR = Path("/home/debian/models/qwen35-08b")
MODEL_Q8 = MODEL_DIR / "Qwen3.5-0.8B-Q8_0.gguf"
MODEL_Q4 = MODEL_DIR / "Qwen3.5-0.8B-Q4_0.gguf"
FINETUNED_DIR = Path(__file__).resolve().parent / "finetune"
FINETUNED_Q8 = FINETUNED_DIR / "tj-qwen35-0.8b-Q8_0.gguf"
FINETUNED_Q4 = FINETUNED_DIR / "tj-qwen35-0.8b-Q4_K_M.gguf"

SYSTEM_PROMPT = (
    "You are an offline Jakarta public transit guide (TransJakarta, Mikrotrans, MRT, LRT, KRL Commuter Line, KA Bandara).\n"
    "1. Always call find_route, nearest_stops, or route_info before answering transit questions. Never invent routes, lines, or stops.\n"
    "2. Keep exact stop/station names and qualifiers (e.g. Pluit 1, Pluit BRT, Stasiun MRT Blok M, Stasiun Manggarai). Pass 24h HH:MM `time` only if user mentions a time.\n"
    "3. Reply ONLY in the user's language (Indonesian or English), concise and practical.\n"
    "4. Copy all legs, route/line codes, directions (arah ...), mode tags ([BRT]/[non-BRT]/[MRT]/[LRT Jakarta]/[LRT Jabodebek]/[KRL]/[KA Bandara]), walks, tap/skybridge transfer notes, time, and Rp fare/fare_note strictly from tool output.\n"
    "5. For no_route, ambiguous, or not_found, tell the user honestly using returned candidates/message.\n"
    "6. In follow-up turns, keep the prior origin/destination unless the user changes one or both (e.g. 'how about going to X?' keeps prior origin; 'from there to X' uses prior destination as origin; 'going back' swaps them)."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "find_route",
            "description": "Find offline Jakarta transit routes (TransJakarta, Mikrotrans, MRT, LRT, KRL, KA Bandara) between two places.",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string", "description": "Start place, stop, or station."},
                    "destination": {"type": "string", "description": "End place, stop, or station."},
                    "waypoints": {"type": "string", "description": "Optional intermediate stopover(s) separated by | in order (for multi-stop trips)."},
                    "time": {"type": "string", "description": "Optional 24h HH:MM if mentioned."},
                    "brt_only": {"type": "boolean", "description": "True for TransJakarta BRT corridors only."},
                    "prefer_seat": {"type": "boolean", "description": "True when user prefers boarding/transferring closer to a route's start terminus for a better chance to get a seat even if it takes longer."},
                },
                "required": ["origin", "destination"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "nearest_stops",
            "description": "Nearest BRT/non-BRT stops and MRT/LRT/KRL stations (use for closest stops or comparing X vs X 1).",
            "parameters": {
                "type": "object",
                "properties": {
                    "place": {"type": "string", "description": "Place, stop, or station name."},
                },
                "required": ["place"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "route_info",
            "description": "Hours, fare, and stops for a numbered bus route or rail line (e.g. 6B, MRT-NS, KRL-B, LRT-BK).",
            "parameters": {
                "type": "object",
                "properties": {
                    "route": {"type": "string", "description": "Exact route or rail line code from user."},
                },
                "required": ["route"],
            },
        },
    },
]


def _http_json(url: str, method: str = "GET", payload: dict | None = None, timeout: int = 120) -> dict:
    parsed = urllib.parse.urlparse(url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname, parsed.port, timeout=timeout)
    path = parsed.path or "/"
    if parsed.query:
        path += "?" + parsed.query
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    try:
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.status >= 400:
            raise RuntimeError(f"HTTP {resp.status} from {url}: {raw[:500]}")
        return json.loads(raw)
    finally:
        conn.close()


class LlamaServerManager:
    def __init__(self, model_path: Path, port: int = 8089, host: str = "127.0.0.1", cpu: bool = False):
        self.model_path = Path(model_path)
        self.port = port
        self.host = host
        self.cpu = cpu
        self.proc: subprocess.Popen | None = None
        self.api_url = f"http://{host}:{port}"

    def start(self, timeout_sec: int = 60) -> str:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        cmd = [
            "llama-server",
            "-m", str(self.model_path),
            "--host", self.host,
            "--port", str(self.port),
            "-ngl", "0" if self.cpu else "99",
            "-c", "8192",
            "--jinja",
            "--reasoning", "off",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        atexit.register(self.stop)

        deadline = time.time() + timeout_sec
        health_url = f"{self.api_url}/health"
        while time.time() < deadline:
            if self.proc.poll() is not None:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"llama-server exited early ({self.proc.returncode}): {err[-1000:]}")
            try:
                data = _http_json(health_url, timeout=2)
                if data.get("status") == "ok":
                    return self.api_url
            except Exception:
                pass
            time.sleep(0.3)
        self.stop()
        raise TimeoutError(f"llama-server failed to become ready within {timeout_sec}s")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3)
        self.proc = None


def parse_inline_tool_calls(content: str) -> list[dict]:
    """Fallback parser if a tiny model emits <tool_call>{...}</tool_call> in content."""
    if not content:
        return []
    calls = []
    for idx, m in enumerate(re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, re.DOTALL)):
        try:
            obj = json.loads(m.group(1))
            name = obj.get("name")
            args = obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if name in ("find_route", "nearest_stops", "route_info"):
                calls.append(
                    {
                        "id": f"inline_{idx}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                )
        except Exception:
            continue
    return calls


def format_tool_for_llm(name: str, res: dict) -> dict:
    """Flatten tool JSON into concise, unambiguous steps so tiny LLMs stay grounded."""
    if res.get("status") == "no_route":
        qt = res.get("query_time", "")
        hint = (
            f"No active TransJakarta route found from {res.get('origin')} to {res.get('destination')} at {qt} WIB. "
            "Many Non-BRT, Mikrotrans (JAK), and shuttle routes (e.g. 7W) only operate around 05:00-22:00. "
            "Tell the user honestly that no route is active right now; do NOT invent routes or stops."
        )
        return {
            "status": "no_route",
            "origin": res.get("origin"),
            "destination": res.get("destination"),
            "query_time": qt,
            "message": hint,
        }
    if res.get("status") != "ok":
        return res
    if name == "find_route":
        opts_out = []
        for opt in res.get("options", [])[:3]:
            steps = []
            ws = opt.get("walk_start")
            if ws:
                wt = f" [{ws['to_stop_type']}]" if ws.get("to_stop_type") else ""
                steps.append(f"Walk {ws['walk_m']} m ({ws['walk_min']} min) to {ws['to_stop']}{wt}")
            tds = {td["after_leg"]: td for td in opt.get("transfers_detail", [])}
            for i, leg in enumerate(opt.get("legs", []), start=1):
                bt = f" [{leg['board_stop_type']}]" if leg.get("board_stop_type") else ""
                at = f" [{leg['alight_stop_type']}]" if leg.get("alight_stop_type") else ""
                steps.append(
                    f"Take {leg['category']} {leg['route']} (arah {leg['headsign']}) "
                    f"from {leg['board_stop']}{bt} to {leg['alight_stop']}{at} "
                    f"({leg['num_stops']} stops, ~{leg['est_ride_min']} min)"
                )
                if i in tds:
                    td = tds[i]
                    tt = td.get("transfer_type")
                    if tt == "in_station_brt":
                        steps.append(f"Transfer inside {td['to_stop']} [BRT] halte (no tap-out)")
                    elif tt == "in_station_rail":
                        steps.append(f"Transfer inside {td['to_stop']} [{td['to_stop_type']}] station (change platform, no tap-out)")
                    elif tt == "skybridge_brt":
                        steps.append(
                            f"Transfer via skybridge {td['walk_m']} m ({td['walk_min']} min, no tap-out) "
                            f"from {td['from_stop']} [BRT] to {td['to_stop']} [BRT]"
                        )
                    elif tt == "intermodal_skybridge":
                        steps.append(
                            f"Transfer via skybridge {td['walk_m']} m ({td['walk_min']} min, tap out & tap in) "
                            f"from {td['from_stop']} [{td['from_stop_type']}] to {td['to_stop']} [{td['to_stop_type']}]"
                        )
                    elif tt == "same_stop_street":
                        note = td.get("tap_note") or "tap card"
                        steps.append(f"Transfer at {td['to_stop']} [{td['to_stop_type']}] ({note})")
                    else:
                        steps.append(
                            f"Exit & walk {td['walk_m']} m ({td['walk_min']} min, tap out & tap in) "
                            f"from {td['from_stop']} [{td['from_stop_type']}] to {td['to_stop']} [{td['to_stop_type']}]"
                        )
            we = opt.get("walk_end")
            if we:
                ft = f" [{we['from_stop_type']}]" if we.get("from_stop_type") else ""
                steps.append(
                    f"Walk {we['walk_m']} m ({we['walk_min']} min) from {we['from_stop']}{ft} to {res['destination']}"
                )
            opt_entry = {
                "option": opt.get("option", len(opts_out) + 1),
                "transfers": opt.get("transfers", 0),
                "total_time_min": opt.get("est_total_min"),
                "fare_rp": opt.get("est_fare_idr"),
                "steps": steps,
            }
            if opt.get("fare_note"):
                opt_entry["fare_note"] = opt["fare_note"]
            opts_out.append(opt_entry)
        out = {
            "status": "ok",
            "origin": res["origin"],
            "destination": res["destination"],
            "query_time": res["query_time"],
            "options": opts_out,
        }
        if res.get("warning"):
            out["warning"] = res["warning"]
        return out
    if name == "nearest_stops":
        return {
            "status": "ok",
            "place": res["place"],
            "stops": [
                f"{s['stop_name']} [{s.get('stop_type') or ('BRT' if s['is_brt'] else 'non-BRT')}] ({s['distance_m']} m / {s['walk_min']} min walk, routes: {', '.join(s['routes'][:6])})"
                for s in res.get("nearest_stops", [])[:5]
            ],
        }
    return res


def _extract_last_trip(messages: list[dict]) -> tuple[str | None, str | None]:
    """Return the most recent (origin, destination) from prior find_route tool calls/results."""
    last_orig: str | None = None
    last_dest: str | None = None
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                if fn.get("name") == "find_route":
                    raw = fn.get("arguments", "{}")
                    try:
                        a = json.loads(raw) if isinstance(raw, str) else dict(raw)
                    except Exception:
                        continue
                    o = str(a.get("origin", "")).strip()
                    d = str(a.get("destination", "")).strip()
                    if o:
                        last_orig = o
                    if d:
                        last_dest = d
        elif m.get("role") == "tool":
            try:
                p = json.loads(m.get("content") or "{}")
            except Exception:
                continue
            if p.get("status") in ("ok", "no_route") and p.get("origin") and p.get("destination"):
                last_orig = str(p["origin"]).strip()
                last_dest = str(p["destination"]).strip()
    return last_orig, last_dest


def _extract_shown_for_pair(messages: list[dict], orig: str, dest: str) -> tuple[list[tuple[str, ...]], list[str]]:
    """Collect route combos & individual route codes previously shown for this (origin, dest) pair."""
    combos: list[tuple[str, ...]] = []
    routes_seen: list[str] = []
    ol, dl = orig.strip().lower(), dest.strip().lower()
    for m in messages:
        if m.get("role") != "tool":
            continue
        try:
            p = json.loads(m.get("content") or "{}")
        except Exception:
            continue
        po = str(p.get("origin") or "").strip().lower()
        pd = str(p.get("destination") or "").strip().lower()
        if not po or not pd:
            continue
        # Match same pair (substring-tolerant for alias vs canonical name)
        if not ((po == ol or po in ol or ol in po) and (pd == dl or pd in dl or dl in pd)):
            continue
        if isinstance(p.get("shown_combos"), list):
            for c in p["shown_combos"]:
                if isinstance(c, list) and c:
                    combos.append(tuple(str(x) for x in c))
                    for x in c:
                        if str(x) not in routes_seen:
                            routes_seen.append(str(x))
        elif isinstance(p.get("options"), list):
            for opt in p["options"]:
                c_list = []
                for step in opt.get("steps", []):
                    mt = re.match(r"Take .+? ([A-Za-z0-9.-]+) \(arah ", step)
                    if mt:
                        rc = mt.group(1)
                        c_list.append(rc)
                        if rc not in routes_seen:
                            routes_seen.append(rc)
                if c_list:
                    combos.append(tuple(c_list))
    return combos, routes_seen


def _parse_routing_modifiers(user_text: str, router: TJRouter) -> dict:
    """Parse optional natural-language routing preferences (alternative/longer, cheaper, mode filters, via)."""
    s = (user_text or "").strip()
    sl = s.lower()
    mods: dict = {
        "preference": "balanced",
        "avoid_modes": [],
        "only_modes": [],
        "hard_avoid_routes": [],
        "via": None,
        "has_modifier": False,
    }

    # 1. Preference
    if re.search(r"\b(?:other\s+route|another\s+route|different\s+route|alternative|longer\s+route|more\s+options|rute\s+lain|jalur\s+lain|opsi\s+lain|alternatif|cara\s+lain|lebih\s+lama)\b", sl):
        mods["preference"] = "alternative"
        mods["has_modifier"] = True
    elif re.search(r"\b(?:cheaper|cheapest|lowest\s+fare|termurah|paling\s+murah|lebih\s+murah|hemat)\b", sl):
        mods["preference"] = "cheapest"
        mods["has_modifier"] = True
    elif re.search(r"\b(?:fewest\s+transfer|less\s+transfer|fewer\s+transfer|sedikit\s+transit|paling\s+sedikit\s+transit|minim\s+transit)\b", sl):
        mods["preference"] = "fewest_transfers"
        mods["has_modifier"] = True

    # 2. Avoid / only modes
    if re.search(r"\b(?:no|without|avoid|tanpa|jangan(?:\s+naik)?|gak\s+pake|ga\s+pake)\s+krl\b", sl):
        mods["avoid_modes"].append("krl")
        mods["has_modifier"] = True
    if re.search(r"\b(?:no|without|avoid|tanpa|jangan(?:\s+naik)?|gak\s+pake|ga\s+pake)\s+mrt\b", sl):
        mods["avoid_modes"].append("mrt")
        mods["has_modifier"] = True
    if re.search(r"\b(?:no|without|avoid|tanpa|jangan(?:\s+naik)?|gak\s+pake|ga\s+pake)\s+lrt\b", sl):
        mods["avoid_modes"].append("lrt")
        mods["has_modifier"] = True
    if re.search(r"\b(?:no|without|avoid|tanpa|jangan(?:\s+naik)?)\s+(?:mikrotrans|jaklingko|angkot)\b", sl):
        mods["avoid_modes"].append("mikrotrans")
        mods["has_modifier"] = True
    if re.search(r"\b(?:no|without|avoid|tanpa)\s+(?:ka\s+bandara|airport\s+train|basoetta)\b", sl):
        mods["avoid_modes"].append("ka_bandara")
        mods["has_modifier"] = True
    if re.search(r"\b(?:bus\s+only|tj\s+only|transjakarta\s+only|transjakarta\s+aja|tj\s+aja|busway\s+aja|bus\s+aja|no\s+train|no\s+rail|tanpa\s+kereta)\b", sl):
        mods["avoid_modes"].append("rail")
        mods["has_modifier"] = True
    if re.search(r"\b(?:rail\s+only|train\s+only|kereta\s+aja|krl\s+aja|mrt\s+aja)\b", sl):
        if "krl aja" in sl:
            mods["only_modes"] = ["krl"]
        elif "mrt aja" in sl:
            mods["only_modes"] = ["mrt"]
        else:
            mods["only_modes"] = ["rail"]
        mods["has_modifier"] = True

    # 3. Explicit avoided route codes ("avoid 4C", "tanpa T31", "jangan naik 1B")
    for m in re.finditer(r"\b(?:avoid|without|no|tanpa|jangan(?:\s+naik)?)\s+(?:rute\s+|bus\s+|koridor\s+)?([A-Za-z0-9.-]{1,8})\b", s, re.IGNORECASE):
        code = m.group(1)
        if code.lower() in router.routes_by_short:
            mods["hard_avoid_routes"].append(code)
            mods["has_modifier"] = True

    # 4. Explicit via waypoint ("via Blok M", "lewat Dukuh Atas", "mampir Kota Tua")
    m_via = re.search(
        r"\b(?:via|lewat|mampir(?:\s+di|\s+ke)?|through)\s+([a-zA-Z0-9.\s-]{2,36}?)(?:\?|$|,|\bdulu\b|\baja\b|\bplease\b|\bdong\b|\binstead\b)",
        s,
        re.IGNORECASE,
    )
    if m_via:
        cand = m_via.group(1).strip()
        if cand and not re.match(r"^(?:koridor|corridor|tol|krl|mrt|lrt|bus|tj)\b", cand, re.IGNORECASE):
            if router.resolve_place(cand).get("status") == "ok":
                mods["via"] = cand
                mods["has_modifier"] = True

    return mods


def _compact_history(messages: list[dict], max_user_turns: int = 6) -> list[dict]:
    """Keep system prompt + recent user turns and compact completed prior tool JSON so multi-turn stays fast & bounded."""
    if not messages:
        return [{"role": "system", "content": SYSTEM_PROMPT}]
    sys_msg = messages[0] if messages[0].get("role") == "system" else {"role": "system", "content": SYSTEM_PROMPT}
    rest = messages[1:] if messages[0].get("role") == "system" else list(messages)

    # Trim to at most max_user_turns on user-message boundaries
    user_idxs = [i for i, m in enumerate(rest) if m.get("role") == "user"]
    if len(user_idxs) > max_user_turns:
        rest = rest[user_idxs[-max_user_turns]:]

    # Compact completed prior tool payloads into concise metadata (origin/destination/status/shown_combos)
    # so context never explodes on 3-10+ turn conversations while preserving full trip memory.
    compacted: list[dict] = []
    for m in rest:
        if m.get("role") == "tool":
            try:
                p = json.loads(m.get("content") or "{}")
                if "options" in p:
                    shown_combos = []
                    for opt in p.get("options") or []:
                        combo = []
                        for step in opt.get("steps", []):
                            mt = re.match(r"Take .+? ([A-Za-z0-9.-]+) \(arah ", step)
                            if mt:
                                combo.append(mt.group(1))
                        if combo:
                            shown_combos.append(combo)
                    slim = {
                        "status": p.get("status"),
                        "origin": p.get("origin"),
                        "destination": p.get("destination"),
                        "query_time": p.get("query_time"),
                        "options_count": len(p.get("options") or []),
                        "shown_combos": shown_combos,
                    }
                    compacted.append({**m, "content": json.dumps(slim, ensure_ascii=False)})
                    continue
            except Exception:
                pass
        compacted.append(m)
    return [sys_msg] + compacted


class TJAssistant:
    def __init__(
        self,
        router: TJRouter,
        api_url: str,
        default_time: str | None = None,
        debug: bool = False,
        force_first_tool: bool = True,
    ):
        self.router = router
        self.api_url = api_url.rstrip("/")
        self.default_time = default_time
        self.debug = debug
        self.force_first_tool = force_first_tool

    def _exec_tool(self, name: str, args: dict, routing_mods: dict | None = None, history_msgs: list[dict] | None = None) -> tuple[dict, float]:
        t0 = time.perf_counter()
        if name == "find_route":
            time_arg = args.get("time") or self.default_time
            mods = routing_mods or {}
            orig_s = str(args.get("origin", ""))
            dest_s = str(args.get("destination", ""))
            excl_combos: list[tuple[str, ...]] = []
            soft_avoid: list[str] = []
            if mods.get("preference") == "alternative" and history_msgs:
                excl_combos, soft_avoid = _extract_shown_for_pair(history_msgs, orig_s, dest_s)
            res = self.router.find_route(
                origin=orig_s,
                destination=dest_s,
                time_str=str(time_arg) if time_arg else None,
                brt_only=bool(args.get("brt_only", False)),
                avoid_routes=soft_avoid or None,
                hard_avoid_routes=mods.get("hard_avoid_routes") or None,
                exclude_combos=excl_combos or None,
                avoid_modes=mods.get("avoid_modes") or None,
                only_modes=mods.get("only_modes") or None,
                preference=mods.get("preference", "balanced"),
                via=mods.get("via"),
            )
            # Keep top 3 diverse options (e.g. BRT single-tap, fewest transfers, fastest)
            if res.get("status") == "ok" and len(res.get("options", [])) > 3:
                res = dict(res)
                res["options"] = res["options"][:3]
        elif name == "nearest_stops":
            res = self.router.nearest_stops(str(args.get("place", "")))
        elif name == "route_info":
            res = self.router.route_info(str(args.get("route", "")))
            if res.get("status") == "ok":
                # Keep compact directions summary if super long
                res = dict(res)
                for d in res.get("directions", []):
                    if len(d.get("stops", [])) > 28:
                        stops = d["stops"]
                        d["stops"] = stops[:12] + ["..."] + stops[-12:]
        else:
            res = {"status": "error", "message": f"Unknown tool: {name}"}
        ms = (time.perf_counter() - t0) * 1000.0
        return res, ms

    def ask(self, user_text: str, history: list[dict] | None = None) -> dict:
        messages = _compact_history(list(history)) if history else [{"role": "system", "content": SYSTEM_PROMPT}]
        prior_origin, prior_dest = _extract_last_trip(messages)
        routing_mods = _parse_routing_modifiers(user_text, self.router)
        prior_msgs_snapshot = list(messages)
        messages.append({"role": "user", "content": user_text})

        tool_log = []
        seen_calls: set[tuple[str, str]] = set()
        total_llm_ms = 0.0
        total_router_ms = 0.0
        final_reply = ""
        last_tool_view: dict | None = None

        for step in range(3):
            payload = {
                "messages": messages,
                "tools": TOOLS,
                "temperature": 0.0,
                "max_tokens": 768,
                "frequency_penalty": 0.2,
            }
            if step == 0 and (self.force_first_tool or (routing_mods["has_modifier"] and prior_origin and prior_dest)):
                payload["tool_choice"] = "required"
            elif last_tool_view and last_tool_view.get("status") in ("no_route", "ambiguous", "not_found"):
                # Force direct honest text reply instead of re-calling the same tool
                payload["tool_choice"] = "none"
            t_llm = time.perf_counter()
            try:
                resp = _http_json(f"{self.api_url}/v1/chat/completions", method="POST", payload=payload, timeout=120)
            except RuntimeError:
                # Fallback if backend does not support tool_choice="required"/"none"
                payload.pop("tool_choice", None)
                resp = _http_json(f"{self.api_url}/v1/chat/completions", method="POST", payload=payload, timeout=120)
            llm_ms = (time.perf_counter() - t_llm) * 1000.0
            total_llm_ms += llm_ms

            msg = resp["choices"][0]["message"]
            tool_calls = msg.get("tool_calls") or []
            content = (msg.get("content") or "").strip()

            if not tool_calls and content:
                tool_calls = parse_inline_tool_calls(content)

            if self.debug:
                print(f"\n[debug step {step+1}] llm={llm_ms:.0f}ms tool_calls={len(tool_calls)}")
                if msg.get("reasoning_content"):
                    print(f"  reasoning: {msg['reasoning_content'][:200]}")

            if not tool_calls:
                final_reply = content
                messages.append({"role": "assistant", "content": final_reply})
                break

            # Guard against duplicate looping tool calls by tiny models
            deduped_calls = []
            for tc in tool_calls:
                sig = (tc["function"]["name"], tc["function"].get("arguments", "{}"))
                if sig in seen_calls:
                    continue
                seen_calls.add(sig)
                deduped_calls.append(tc)
            if not deduped_calls:
                if last_tool_view and last_tool_view.get("status") == "no_route":
                    final_reply = last_tool_view["message"]
                else:
                    final_reply = content or "(No additional route details found.)"
                messages.append({"role": "assistant", "content": final_reply})
                break

            tool_calls = deduped_calls
            assistant_msg = {"role": "assistant", "content": content or "", "tool_calls": tool_calls}
            messages.append(assistant_msg)

            for tc in tool_calls:
                fn = tc["function"]
                name = fn["name"]
                raw_args = fn.get("arguments", "{}")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    args = {}
                # Safety guard for follow-up turns if tiny model duplicates destination into origin
                if name == "find_route" and (prior_origin or prior_dest):
                    o_val = str(args.get("origin", "")).strip()
                    d_val = str(args.get("destination", "")).strip()
                    if o_val and d_val and o_val.lower() == d_val.lower():
                        if prior_origin and prior_origin.lower() != d_val.lower():
                            args["origin"] = prior_origin
                            fn["arguments"] = json.dumps(args, ensure_ascii=False)
                        elif prior_dest and prior_dest.lower() != o_val.lower():
                            args["destination"] = prior_dest
                            fn["arguments"] = json.dumps(args, ensure_ascii=False)
                    elif not o_val and d_val and prior_origin:
                        args["origin"] = prior_origin
                        fn["arguments"] = json.dumps(args, ensure_ascii=False)
                    elif o_val and not d_val and prior_dest:
                        args["destination"] = prior_dest
                        fn["arguments"] = json.dumps(args, ensure_ascii=False)
                result, r_ms = self._exec_tool(name, args, routing_mods=routing_mods, history_msgs=prior_msgs_snapshot)
                llm_view = format_tool_for_llm(name, result)
                last_tool_view = llm_view
                total_router_ms += r_ms
                tool_log.append({"name": name, "args": args, "result": result, "router_ms": round(r_ms, 1)})
                if self.debug:
                    print(f"  -> tool {name}({json.dumps(args, ensure_ascii=False)}) [{r_ms:.1f}ms]")
                    print(f"     {json.dumps(llm_view, ensure_ascii=False)[:600]}")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", f"call_{step}"),
                        "content": json.dumps(llm_view, ensure_ascii=False),
                    }
                )
        else:
            final_reply = "(Stopped after max tool iterations.)"

        return {
            "reply": final_reply,
            "tool_calls": tool_log,
            "llm_ms": round(total_llm_ms, 1),
            "router_ms": round(total_router_ms, 1),
            "history": messages,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Offline TransJakarta Assistant")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--quant", choices=["q8", "q4"], default="q8")
    parser.add_argument("--finetuned", action="store_true", help="Use fine-tuned TJ GGUF under finetune/")
    parser.add_argument("--auto-tool", action="store_true", help="Use tool_choice=auto instead of forcing tool call on turn 1")
    parser.add_argument("--api-url", default=None, help="Connect to an already-running llama-server")
    parser.add_argument("--port", type=int, default=8089)
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference (-ngl 0)")
    parser.add_argument("--ask", default=None, help="Single-shot question")
    parser.add_argument("--time", default=None, help="Default departure time HH:MM")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    if args.model_path:
        model_path = args.model_path
    elif args.finetuned:
        model_path = FINETUNED_Q4 if args.quant == "q4" else FINETUNED_Q8
    else:
        model_path = MODEL_Q4 if args.quant == "q4" else MODEL_Q8
    router = TJRouter(args.db)

    server = None
    try:
        if args.api_url:
            api_url = args.api_url
        else:
            server = LlamaServerManager(model_path, port=args.port, cpu=args.cpu)
            if args.debug:
                mode = "CPU" if args.cpu else "GPU"
                print(f"[debug] Starting llama-server ({mode}): {model_path.name} ...")
            api_url = server.start()

        agent = TJAssistant(
            router,
            api_url,
            default_time=args.time,
            debug=args.debug,
            force_first_tool=not args.auto_tool,
        )

        if args.ask:
            out = agent.ask(args.ask)
            print(out["reply"])
            if args.debug:
                print(
                    f"\n[stats] llm={out['llm_ms']:.0f}ms router={out['router_ms']:.1f}ms "
                    f"tool_calls={len(out['tool_calls'])}"
                )
            return

        print("TransJakarta Offline Hybrid Assistant (type 'exit' to quit)")
        history = None
        while True:
            try:
                q = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not q or q.lower() in ("exit", "quit", "q"):
                break
            out = agent.ask(q, history=history)
            history = out["history"]
            print(f"\nTJ Bot: {out['reply']}")
            if args.debug:
                print(f"[stats] llm={out['llm_ms']:.0f}ms router={out['router_ms']:.1f}ms")
    finally:
        if server:
            server.stop()


if __name__ == "__main__":
    main()
