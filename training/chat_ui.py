#!/usr/bin/env python3
"""Temporary zero-dependency split-screen chat + 100% offline vector map UI
for testing the Hybrid Offline TransJakarta Assistant."""

import argparse
import json
import mimetypes
import re
import signal
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from assistant import (
    FINETUNED_Q4,
    FINETUNED_Q8,
    MODEL_Q4,
    MODEL_Q8,
    LlamaServerManager,
    TJAssistant,
    format_tool_for_llm,
)
from router import DEFAULT_DB, TJRouter

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
PMTILES_FILE = BASE_DIR / "data" / "jakarta.pmtiles"

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Jakarta Transit Offline AI — TJ • MRT • LRT • KRL</title>
<link rel="stylesheet" href="/static/maplibre-gl.css" />
<script src="/static/maplibre-gl.js"></script>
<script src="/static/pmtiles.js"></script>
<script src="/static/protomaps-basemaps.js"></script>
<style>
  :root {
    --bg: #0b1120;
    --panel: #131c2e;
    --panel-2: #0f172a;
    --border: #26334d;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent-2: #0ea5e9;
    --user-bg: #0369a1;
    --bot-bg: #182235;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    height: 100dvh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  header {
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    padding: 9px 14px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    z-index: 20;
  }
  .title-wrap { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  h1 { margin: 0; font-size: 15px; font-weight: 700; }
  .badge {
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(56,189,248,0.14);
    color: var(--accent);
    border: 1px solid rgba(56,189,248,0.35);
    font-weight: 600;
  }
  .badge.ok {
    background: rgba(34,197,94,0.14);
    color: #4ade80;
    border-color: rgba(34,197,94,0.35);
  }
  .controls {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    font-size: 12.5px;
  }
  select, button {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 5px 9px;
    font-size: 12.5px;
    cursor: pointer;
  }
  button:hover { border-color: var(--accent); }
  #mobile-toggle { display: none; }

  .presets {
    background: var(--panel-2);
    border-bottom: 1px solid var(--border);
    padding: 6px 12px;
    display: flex;
    gap: 6px;
    overflow-x: auto;
    white-space: nowrap;
  }
  .chip {
    font-size: 11.5px;
    padding: 4px 10px;
    border-radius: 999px;
    background: var(--panel);
    border: 1px solid var(--border);
    color: var(--text);
    cursor: pointer;
    flex-shrink: 0;
  }
  .chip:hover { border-color: var(--accent); color: var(--accent); }

  .workspace {
    flex: 1;
    display: flex;
    min-height: 0;
    overflow: hidden;
  }
  .chat-pane {
    width: 45%;
    min-width: 360px;
    display: flex;
    flex-direction: column;
    border-right: 1px solid var(--border);
    background: var(--bg);
    min-height: 0;
  }
  .map-pane {
    flex: 1;
    position: relative;
    background: #0b1220;
    min-height: 0;
  }
  #map { width: 100%; height: 100%; }

  #chat {
    flex: 1;
    overflow-y: auto;
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .msg { display: flex; flex-direction: column; max-width: 94%; }
  .msg.user { align-self: flex-end; }
  .msg.bot { align-self: flex-start; width: 100%; }
  .bubble {
    padding: 10px 13px;
    border-radius: 13px;
    line-height: 1.48;
    font-size: 13.5px;
    word-break: break-word;
  }
  .msg.user .bubble {
    background: var(--user-bg);
    color: #fff;
    border-bottom-right-radius: 4px;
  }
  .msg.bot .bubble {
    background: var(--bot-bg);
    border: 1px solid var(--border);
    border-bottom-left-radius: 4px;
  }
  .bubble ol, .bubble ul { margin: 5px 0; padding-left: 19px; }
  .bubble li { margin: 2px 0; }
  .bubble p { margin: 4px 0; }

  .route-cards {
    margin-top: 7px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .route-card {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 8px 10px;
    font-size: 12px;
    cursor: pointer;
    transition: border-color 0.15s, background 0.15s;
  }
  .route-card:hover { border-color: var(--accent); }
  .route-card.active {
    border-color: var(--accent);
    background: rgba(56,189,248,0.08);
    box-shadow: inset 3px 0 0 var(--accent);
  }
  .route-card-hdr {
    display: flex;
    gap: 6px;
    align-items: center;
    flex-wrap: wrap;
    margin-bottom: 4px;
    font-weight: 600;
    color: var(--accent);
  }
  .pill {
    font-size: 10.5px;
    padding: 2px 7px;
    border-radius: 999px;
    background: rgba(148,163,184,0.16);
    color: var(--text);
    font-weight: 600;
  }
  .pill.cheap { background: rgba(34,197,94,0.18); color: #4ade80; }
  .route-card ol { margin: 4px 0 0 0; padding-left: 18px; }
  .route-card li { margin: 2px 0; color: #cbd5e1; }

  .meta {
    margin-top: 5px;
    font-size: 11px;
    color: var(--muted);
    display: flex;
    gap: 10px;
    align-items: center;
    flex-wrap: wrap;
  }
  details.debug {
    margin-top: 5px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 5px 9px;
    font-size: 11.5px;
  }
  details.debug summary { cursor: pointer; color: var(--accent); font-weight: 600; user-select: none; }
  pre {
    margin: 5px 0 0 0;
    white-space: pre-wrap;
    word-break: break-word;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    color: #cbd5e1;
    max-height: 220px;
    overflow-y: auto;
  }

  .composer-wrap {
    background: var(--panel);
    border-top: 1px solid var(--border);
    padding: 10px 12px;
  }
  form#composer { display: flex; gap: 8px; }
  #input {
    flex: 1;
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 9px 12px;
    font-size: 13.5px;
    outline: none;
  }
  #input:focus { border-color: var(--accent); }
  #send {
    background: var(--accent-2);
    color: #fff;
    border: none;
    padding: 9px 16px;
    border-radius: 10px;
    font-weight: 600;
  }
  #send:disabled { opacity: 0.5; cursor: not-allowed; }
  .typing { color: var(--muted); font-style: italic; }

  /* Floating Map HUD */
  .map-hud {
    position: absolute;
    top: 12px;
    left: 12px;
    right: 54px;
    z-index: 10;
    display: flex;
    flex-direction: column;
    gap: 6px;
    pointer-events: none;
  }
  .hud-card {
    background: rgba(15, 23, 42, 0.88);
    backdrop-filter: blur(8px);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 8px 11px;
    max-width: 460px;
    pointer-events: auto;
    font-size: 12px;
  }
  .hud-title {
    font-weight: 700;
    font-size: 13px;
    color: #f8fafc;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .hud-opts { display: flex; gap: 5px; flex-wrap: wrap; margin-top: 6px; }
  .hud-opt-btn {
    font-size: 11px;
    padding: 3px 8px;
    border-radius: 999px;
    background: var(--panel);
    border: 1px solid var(--border);
    color: var(--text);
  }
  .hud-opt-btn.active {
    background: rgba(56,189,248,0.22);
    border-color: var(--accent);
    color: #fff;
  }
  .legend {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    margin-top: 6px;
  }
  .leg-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(30,41,59,0.9);
    border: 1px solid var(--border);
  }
  .leg-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    display: inline-block;
  }

  /* Custom Map Markers */
  .tj-marker {
    display: flex;
    flex-direction: column;
    align-items: center;
    cursor: pointer;
    user-select: none;
  }
  .tj-pin {
    padding: 3px 7px;
    border-radius: 8px;
    font-size: 11px;
    font-weight: 700;
    color: #fff;
    white-space: nowrap;
    box-shadow: 0 2px 8px rgba(0,0,0,0.65);
    border: 1.5px solid rgba(255,255,255,0.85);
    max-width: 170px;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .tj-pin.origin { background: #16a34a; }
  .tj-pin.destination { background: #dc2626; }
  .tj-pin.transfer { background: #d97706; }
  .tj-pin.board, .tj-pin.alight { background: #0284c7; }
  .tj-pin.brt { background: #0284c7; }
  .tj-pin.nonbrt { background: #475569; }
  .tj-stem {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-top: 2px;
    border: 2px solid #fff;
    background: #0f172a;
    box-shadow: 0 1px 4px rgba(0,0,0,0.7);
  }

  /* Dark MapLibre Popup */
  .maplibregl-popup-content {
    background: #0f172a !important;
    color: #e2e8f0 !important;
    border: 1px solid #334155;
    border-radius: 10px !important;
    padding: 8px 11px !important;
    font-size: 12px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.55) !important;
  }
  .maplibregl-popup-tip { border-top-color: #0f172a !important; border-bottom-color: #0f172a !important; }
  .maplibregl-popup-close-button { color: #94a3b8 !important; font-size: 15px; padding: 2px 6px; }

  @media (max-width: 900px) {
    #mobile-toggle { display: inline-block; }
    .workspace { flex-direction: column; }
    .chat-pane { width: 100%; min-width: 0; border-right: none; flex: 1; }
    .map-pane { display: none; width: 100%; flex: 1; }
    body.show-map .chat-pane { display: none; }
    body.show-map .map-pane { display: block; }
  }
</style>
</head>
<body>
  <header>
    <div class="title-wrap">
      <h1>Jakarta Transit Offline AI</h1>
      <span class="badge" id="model-badge">loading...</span>
      <span class="badge ok">Offline Map • TJ + MRT + LRT + KRL</span>
    </div>
    <div class="controls">
      <button id="mobile-toggle" type="button">Show Map</button>
      <label>Time:
        <select id="time-select">
          <option value="">Current</option>
          <option value="10:00" selected>10:00</option>
          <option value="17:30">17:30</option>
          <option value="23:30">23:30</option>
        </select>
      </label>
      <label style="display:flex;align-items:center;gap:4px;">
        <input type="checkbox" id="auto-tool" checked />
        auto-tool
      </label>
      <button id="reset-btn" type="button">Reset</button>
    </div>
  </header>

  <div class="presets">
    <span class="chip" data-q="i am on shelter pik 2, how do i go to bandara halim perdanakusuma?">PIK 2 → Bandara Halim</span>
    <span class="chip" data-q="dari Stasiun Bekasi ke SCBD naik apa?">Bekasi → SCBD (KRL+MRT)</span>
    <span class="chip" data-q="dari Kelapa Gading ke Blok M naik LRT / MRT / TJ gimana?">Kelapa Gading → Blok M</span>
    <span class="chip" data-q="dari Grand Indonesia ke Lebak Bulus naik apa?">GI → Lebak Bulus (MRT/TJ)</span>
    <span class="chip" data-q="dari Pulo Gadung ke Bandara Soekarno Hatta naik apa?">Pulo Gadung → Soetta</span>
    <span class="chip" data-q="i am on the halte layur, what i need to do to go to PIK 2?">Halte Layur → PIK 2</span>
    <span class="chip" data-q="dari Stasiun Serpong ke Bundaran HI naik apa?">Serpong → Bundaran HI</span>
    <span class="chip" data-q="dari Stasiun KCIC Halim ke Dukuh Atas naik apa?">KCIC Halim → Dukuh Atas</span>
    <span class="chip" data-q="halte atau stasiun paling deket dari SCBD apa ya?">Nearest SCBD</span>
    <span class="chip" data-q="Koridor 6B lewat mana aja?">Route 6B map</span>
  </div>

  <div class="workspace">
    <section class="chat-pane">
      <main id="chat">
        <div class="msg bot">
          <div class="bubble">
            Halo! Aku asisten transportasi umum Jakarta <b>100% offline</b> (<b>TransJakarta, Mikrotrans, MRT, LRT Jakarta, LRT Jabodebek, KRL, KA Bandara</b> + fine-tuned Qwen3.5-0.8B + peta vektor offline Jabodetabek).<br/>
            Tanya rute apa aja, lanjutkan obrolan (mis. <i>"kalo ke Manggarai gimana?"</i> / <i>"pulangnya?"</i>), lalu klik kartu <b>Option 1 / 2 / 3</b> untuk ganti jalur di peta!
          </div>
        </div>
      </main>
      <div class="composer-wrap">
        <form id="composer">
          <input id="input" type="text" placeholder="Tanya rute TJ / MRT / LRT / KRL... (contoh: dari Shelter PIK 2 ke Manggarai)" autocomplete="off" />
          <button id="send" type="submit">Send</button>
        </form>
      </div>
    </section>

    <section class="map-pane">
      <div id="map"></div>
      <div class="map-hud" id="map-hud">
        <div class="hud-card" id="hud-card">
          <div class="hud-title">
            <span id="hud-heading">Jabodetabek Offline Map</span>
            <div style="display:flex;gap:6px;align-items:center;">
              <button id="alt-btn" type="button" style="padding:2px 8px;font-size:11px;display:none;" title="Find longer or different alternative corridors">Other Route</button>
              <button id="fit-btn" type="button" style="padding:2px 8px;font-size:11px;display:none;">Fit Route</button>
            </div>
          </div>
          <div id="hud-sub" style="color:var(--muted);margin-top:2px;">Ask a route to draw TransJakarta, MRT, LRT & KRL corridors & transfers.</div>
          <div class="hud-opts" id="hud-opts"></div>
          <div class="legend" id="hud-legend"></div>
        </div>
      </div>
    </section>
  </div>

<script>
const chatEl = document.getElementById("chat");
const inputEl = document.getElementById("input");
const sendBtn = document.getElementById("send");
const timeEl = document.getElementById("time-select");
const autoToolEl = document.getElementById("auto-tool");
const resetBtn = document.getElementById("reset-btn");
const badgeEl = document.getElementById("model-badge");
const mobileToggle = document.getElementById("mobile-toggle");
const hudCard = document.getElementById("hud-card");
const hudHeading = document.getElementById("hud-heading");
const hudSub = document.getElementById("hud-sub");
const hudOpts = document.getElementById("hud-opts");
const hudLegend = document.getElementById("hud-legend");
const fitBtn = document.getElementById("fit-btn");
const altBtn = document.getElementById("alt-btn");

let sessionId = "s_" + Math.random().toString(36).slice(2, 10);
let currentMapData = null;
let currentOptIdx = 0;
let activeMarkers = [];
let lastBounds = null;
let mapReady = false;

// --- Offline MapLibre GL + PMTiles Setup ---
const pmtilesProtocol = new pmtiles.Protocol();
maplibregl.addProtocol("pmtiles", pmtilesProtocol.tile);

const originBase = window.location.origin;
const baseLayers = basemaps.layers("protomaps", basemaps.namedFlavor("dark"), { lang: "en" });

const map = new maplibregl.Map({
  container: "map",
  center: [106.827, -6.195],
  zoom: 11.2,
  minZoom: 9.5,
  maxZoom: 16.5,
  maxBounds: [[106.45, -6.55], [107.18, -5.92]],
  style: {
    version: 8,
    glyphs: `${originBase}/static/fonts/{fontstack}/{range}.pbf`,
    sprite: `${originBase}/static/sprites/dark`,
    sources: {
      protomaps: {
        type: "vector",
        url: `pmtiles://${originBase}/maps/jakarta.pmtiles`,
        attribution: "Offline OSM / Protomaps + TransJakarta GTFS",
      },
    },
    layers: baseLayers,
  },
});
map.addControl(new maplibregl.NavigationControl(), "top-right");

map.on("load", () => {
  map.addSource("tj-routes", {
    type: "geojson",
    data: { type: "FeatureCollection", features: [] },
  });
  map.addSource("tj-walks", {
    type: "geojson",
    data: { type: "FeatureCollection", features: [] },
  });

  // Bright outer casing for readability on dark map
  map.addLayer({
    id: "tj-routes-casing",
    type: "line",
    source: "tj-routes",
    layout: { "line-join": "round", "line-cap": "round" },
    paint: {
      "line-color": "#020617",
      "line-width": 8.5,
      "line-opacity": 0.9,
    },
  });
  // Soft glow
  map.addLayer({
    id: "tj-routes-glow",
    type: "line",
    source: "tj-routes",
    layout: { "line-join": "round", "line-cap": "round" },
    paint: {
      "line-color": ["get", "color"],
      "line-width": 6.5,
      "line-opacity": 0.35,
    },
  });
  // Core colored route polyline
  map.addLayer({
    id: "tj-routes-core",
    type: "line",
    source: "tj-routes",
    layout: { "line-join": "round", "line-cap": "round" },
    paint: {
      "line-color": ["get", "color"],
      "line-width": 4.2,
      "line-opacity": 0.98,
    },
  });
  // Dashed walking & skybridge transfers
  map.addLayer({
    id: "tj-walks-line",
    type: "line",
    source: "tj-walks",
    layout: { "line-join": "round", "line-cap": "round" },
    paint: {
      "line-color": ["get", "color"],
      "line-width": 3.5,
      "line-dasharray": [2.2, 2.0],
      "line-opacity": 0.95,
    },
  });

  // Click popup on route line
  map.on("click", "tj-routes-core", (e) => {
    const f = e.features && e.features[0];
    if (!f) return;
    const p = f.properties;
    new maplibregl.Popup({ offset: 10 })
      .setLngLat(e.lngLat)
      .setHTML(`<b>${escapeHtml(p.route)}</b> (${escapeHtml(p.category)})<br/>Arah ${escapeHtml(p.headsign)}<br/>${escapeHtml(p.board_stop)} → ${escapeHtml(p.alight_stop)}`)
      .addTo(map);
  });
  map.on("mouseenter", "tj-routes-core", () => { map.getCanvas().style.cursor = "pointer"; });
  map.on("mouseleave", "tj-routes-core", () => { map.getCanvas().style.cursor = ""; });

  mapReady = true;
  if (currentMapData) drawMapData(currentMapData, currentOptIdx);
});

// Brighten very dark TransJakarta brand hex colors so they pop against dark mode
function brightenHex(hex) {
  if (!hex || !hex.startsWith("#") || hex.length !== 7) return "#38bdf8";
  let r = parseInt(hex.slice(1, 3), 16);
  let g = parseInt(hex.slice(3, 5), 16);
  let b = parseInt(hex.slice(5, 7), 16);
  const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  if (lum < 95) {
    const boost = Math.min(2.3, 125 / Math.max(lum, 25));
    r = Math.min(255, Math.round(r * boost + 35));
    g = Math.min(255, Math.round(g * boost + 35));
    b = Math.min(255, Math.round(b * boost + 40));
  }
  return "#" + [r, g, b].map(v => v.toString(16).padStart(2, "0")).join("");
}

function clearMapOverlays() {
  for (const m of activeMarkers) m.remove();
  activeMarkers = [];
  if (mapReady) {
    map.getSource("tj-routes").setData({ type: "FeatureCollection", features: [] });
    map.getSource("tj-walks").setData({ type: "FeatureCollection", features: [] });
  }
  lastBounds = null;
  fitBtn.style.display = "none";
  altBtn.style.display = "none";
}

function addPin(lon, lat, kind, title, popupHtml) {
  const el = document.createElement("div");
  el.className = "tj-marker";
  el.innerHTML = `<div class="tj-pin ${kind}">${escapeHtml(title)}</div><div class="tj-stem"></div>`;
  const marker = new maplibregl.Marker({ element: el, anchor: "bottom" })
    .setLngLat([lon, lat])
    .setPopup(new maplibregl.Popup({ offset: 18 }).setHTML(popupHtml))
    .addTo(map);
  activeMarkers.push(marker);
}

function getFitPadding() {
  const hudH = hudCard ? hudCard.offsetHeight : 140;
  return { top: Math.max(150, hudH + 44), bottom: 55, left: 60, right: 60 };
}

function fitToCoords(coordsList) {
  if (!coordsList.length) return;
  const bounds = new maplibregl.LngLatBounds(coordsList[0], coordsList[0]);
  for (const c of coordsList) bounds.extend(c);
  lastBounds = bounds;
  fitBtn.style.display = "inline-block";
  map.fitBounds(bounds, { padding: getFitPadding(), maxZoom: 14.8, duration: 650 });
}

function drawMapData(md, optIdx = 0) {
  currentMapData = md;
  currentOptIdx = optIdx;
  clearMapOverlays();
  hudOpts.innerHTML = "";
  hudLegend.innerHTML = "";

  if (!md || !mapReady) return;
  const allPts = [];

  if (md.type === "route") {
    const opts = md.options || [];
    if (!opts.length) return;
    altBtn.style.display = "inline-block";
    const idx = Math.min(optIdx, opts.length - 1);
    const opt = opts[idx];
    hudHeading.textContent = `${md.origin.name} → ${md.destination.name}`;
    const tr = opt.transfers === 0 ? "Direct" : `${opt.transfers}x transfer`;
    hudSub.textContent = `Option ${opt.option}: ~${opt.est_total_min} min • ${tr} • Rp ${(opt.est_fare_idr || 0).toLocaleString()}`;

    opts.forEach((o, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "hud-opt-btn" + (i === idx ? " active" : "");
      b.textContent = `Opt ${o.option} (Rp ${(o.est_fare_idr||0).toLocaleString()}, ${o.transfers}tr)`;
      b.onclick = () => selectOption(i);
      hudOpts.appendChild(b);
    });

    const routeFeatures = [];
    for (const lg of (opt.legs || [])) {
      const col = brightenHex(lg.color);
      if (lg.coords && lg.coords.length >= 2) {
        routeFeatures.push({
          type: "Feature",
          properties: {
            route: lg.route,
            category: lg.category,
            headsign: lg.headsign,
            board_stop: lg.board_stop,
            alight_stop: lg.alight_stop,
            color: col,
          },
          geometry: { type: "LineString", coordinates: lg.coords },
        });
        for (const c of lg.coords) allPts.push(c);
      }
      hudLegend.innerHTML += `<span class="leg-pill"><span class="leg-dot" style="background:${col}"></span><b>${escapeHtml(lg.route)}</b> ${escapeHtml(lg.board_stop)} → ${escapeHtml(lg.alight_stop)}</span>`;
    }

    const walkFeatures = [];
    for (const w of (opt.walks || [])) {
      if (w.coords && w.coords.length >= 2) {
        const col = w.kind === "skybridge" ? "#34d399" : "#38bdf8";
        walkFeatures.push({
          type: "Feature",
          properties: { label: w.label, color: col },
          geometry: { type: "LineString", coordinates: w.coords },
        });
        for (const c of w.coords) allPts.push(c);
      }
    }
    if (walkFeatures.length) {
      hudLegend.innerHTML += `<span class="leg-pill"><span class="leg-dot" style="background:#34d399"></span>Skybridge / Walk (dashed)</span>`;
    }

    map.getSource("tj-routes").setData({ type: "FeatureCollection", features: routeFeatures });
    map.getSource("tj-walks").setData({ type: "FeatureCollection", features: walkFeatures });

    for (const mk of (opt.markers || [])) {
      allPts.push([mk.lon, mk.lat]);
      addPin(mk.lon, mk.lat, mk.kind, mk.label, `<b>${escapeHtml(mk.label)}</b><br/>${escapeHtml(mk.sublabel || "")}`);
    }
    fitToCoords(allPts);
  } else if (md.type === "nearest") {
    hudHeading.textContent = `Nearest Stops: ${md.center.name}`;
    hudSub.textContent = `${md.stops.length} nearby TransJakarta stops`;
    allPts.push([md.center.lon, md.center.lat]);
    addPin(md.center.lon, md.center.lat, "destination", md.center.name, `<b>${escapeHtml(md.center.name)}</b>`);
    for (const s of md.stops) {
      allPts.push([s.lon, s.lat]);
      const cls = s.stop_type === "BRT" ? "brt" : "nonbrt";
      addPin(
        s.lon, s.lat, cls,
        `${s.name} (${s.distance_m}m)`,
        `<b>${escapeHtml(s.name)} [${escapeHtml(s.stop_type)}]</b><br/>${s.distance_m} m (~${s.walk_min} min walk)<br/>Routes: ${escapeHtml((s.routes||[]).join(", "))}`
      );
    }
    fitToCoords(allPts);
  } else if (md.type === "route_info") {
    const col = brightenHex(md.color);
    hudHeading.textContent = `Route ${md.route}: ${md.name}`;
    hudSub.textContent = `${md.directions.length} direction(s) mapped`;
    const feats = [];
    md.directions.forEach((d, di) => {
      if (d.coords && d.coords.length >= 2) {
        feats.push({
          type: "Feature",
          properties: {
            route: md.route,
            category: "TransJakarta",
            headsign: d.headsign,
            board_stop: d.stops[0]?.name || "",
            alight_stop: d.stops[d.stops.length - 1]?.name || "",
            color: di === 0 ? col : "#38bdf8",
          },
          geometry: { type: "LineString", coordinates: d.coords },
        });
        for (const c of d.coords) allPts.push(c);
      }
      if (di === 0 && d.stops.length) {
        const first = d.stops[0];
        const last = d.stops[d.stops.length - 1];
        addPin(first.lon, first.lat, "origin", first.name, `<b>Start: ${escapeHtml(first.name)}</b>`);
        addPin(last.lon, last.lat, "destination", last.name, `<b>End: ${escapeHtml(last.name)}</b>`);
      }
    });
    map.getSource("tj-routes").setData({ type: "FeatureCollection", features: feats });
    fitToCoords(allPts);
  }
}

function selectOption(idx) {
  if (!currentMapData || currentMapData.type !== "route") return;
  drawMapData(currentMapData, idx);
  // Highlight matching card in the latest bot message
  const latestCards = chatEl.querySelector(".msg.bot:last-of-type .route-cards");
  if (latestCards) {
    latestCards.querySelectorAll(".route-card").forEach((c, i) => {
      c.classList.toggle("active", i === idx);
    });
  }
}

fitBtn.addEventListener("click", () => {
  if (lastBounds) map.fitBounds(lastBounds, { padding: getFitPadding(), maxZoom: 14.8, duration: 500 });
});

altBtn.addEventListener("click", () => {
  if (sendBtn.disabled) return;
  sendMessage("other route?");
});

mobileToggle.addEventListener("click", () => {
  const showing = document.body.classList.toggle("show-map");
  mobileToggle.textContent = showing ? "Show Chat" : "Show Map";
  if (showing) setTimeout(() => map.resize(), 80);
});

// --- Chat Logic ---
function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderMarkdown(text) {
  const safe = escapeHtml(text || "");
  const lines = safe.split("\n");
  let out = [];
  let inOl = false, inUl = false;
  const closeLists = () => {
    if (inOl) { out.push("</ol>"); inOl = false; }
    if (inUl) { out.push("</ul>"); inUl = false; }
  };
  const inlineFmt = (s) => s
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, "<code>$1</code>");

  for (const raw of lines) {
    const line = raw.trim();
    const mOl = line.match(/^\d+\.\s+(.*)$/);
    const mUl = line.match(/^[-*]\s+(.*)$/);
    if (mOl) {
      if (inUl) { out.push("</ul>"); inUl = false; }
      if (!inOl) { out.push("<ol>"); inOl = true; }
      out.push("<li>" + inlineFmt(mOl[1]) + "</li>");
    } else if (mUl) {
      if (inOl) { out.push("</ol>"); inOl = false; }
      if (!inUl) { out.push("<ul>"); inUl = true; }
      out.push("<li>" + inlineFmt(mUl[1]) + "</li>");
    } else if (!line) {
      closeLists();
    } else {
      closeLists();
      out.push("<p>" + inlineFmt(line) + "</p>");
    }
  }
  closeLists();
  return out.join("");
}

function appendUser(text) {
  const div = document.createElement("div");
  div.className = "msg user";
  div.innerHTML = `<div class="bubble">${escapeHtml(text)}</div>`;
  chatEl.appendChild(div);
  chatEl.scrollTop = chatEl.scrollHeight;
}

function appendBotPlaceholder() {
  const div = document.createElement("div");
  div.className = "msg bot";
  div.innerHTML = `<div class="bubble typing">Thinking & routing offline...</div>`;
  chatEl.appendChild(div);
  chatEl.scrollTop = chatEl.scrollHeight;
  return div;
}

function fillBot(div, data) {
  const tcs = data.tool_calls || [];
  let htmlOut = `<div class="bubble">${renderMarkdown(data.reply)}</div>`;

  // Render clickable route cards bound to this message's map_data
  let cardHtml = "";
  for (const tc of tcs) {
    const v = tc.llm_view || {};
    if (tc.name === "find_route" && v.status === "ok" && Array.isArray(v.options) && v.options.length) {
      let cards = [];
      v.options.forEach((opt, idx) => {
        const cheap = (opt.fare_rp || 0) <= 3500;
        const tr = opt.transfers === 0 ? "Direct" : `${opt.transfers}x transfer`;
        const stepsHtml = (opt.steps || []).map(s => `<li>${escapeHtml(s)}</li>`).join("");
        const noteHtml = opt.fare_note ? `<div style="margin-top:4px;font-size:11px;color:var(--muted);">${escapeHtml(opt.fare_note)}</div>` : "";
        cards.push(`<div class="route-card ${idx === 0 ? 'active' : ''}" data-opt-idx="${idx}">
          <div class="route-card-hdr">
            <span>Option ${opt.option}</span>
            <span class="pill ${cheap ? 'cheap' : ''}">Rp ${(opt.fare_rp || 0).toLocaleString()}</span>
            <span class="pill">${tr}</span>
            <span class="pill">~${opt.total_time_min} min</span>
            <span style="margin-left:auto;font-size:10.5px;color:var(--muted);">Show on map →</span>
          </div>
          <ol>${stepsHtml}</ol>
          ${noteHtml}
        </div>`);
      });
      cardHtml = `<div class="route-cards">${cards.join("")}</div>`;
    }
  }
  htmlOut += cardHtml;

  const toolSummary = tcs.length
    ? tcs.map(tc => `${tc.name}(${JSON.stringify(tc.args)})`).join(", ")
    : "no tool call";
  htmlOut += `<div class="meta">
    <span>LLM: <b>${data.llm_ms} ms</b></span>
    <span>Router: <b>${data.router_ms} ms</b></span>
    <span>Tools: <code>${escapeHtml(toolSummary)}</code></span>
  </div>`;

  if (tcs.length) {
    const debugText = JSON.stringify(tcs.map(tc => ({
      tool: tc.name, args: tc.args, router_ms: tc.router_ms, llm_view: tc.llm_view,
    })), null, 2);
    htmlOut += `<details class="debug"><summary>Inspect tool call & GTFS JSON</summary><pre>${escapeHtml(debugText)}</pre></details>`;
  }

  div.innerHTML = htmlOut;

  // Bind card clicks to redraw map for that option
  if (data.map_data) {
    drawMapData(data.map_data, 0);
    div.querySelectorAll(".route-card").forEach((card) => {
      card.addEventListener("click", () => {
        const idx = parseInt(card.dataset.optIdx, 10) || 0;
        div.querySelectorAll(".route-card").forEach(c => c.classList.remove("active"));
        card.classList.add("active");
        drawMapData(data.map_data, idx);
      });
    });
  }
  chatEl.scrollTop = chatEl.scrollHeight;
}

async function sendMessage(text) {
  const q = text.trim();
  if (!q) return;
  inputEl.value = "";
  sendBtn.disabled = true;
  appendUser(q);
  const botDiv = appendBotPlaceholder();
  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: sessionId,
        message: q,
        time: timeEl.value || null,
        auto_tool: autoToolEl.checked,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Server error");
    fillBot(botDiv, data);
  } catch (err) {
    botDiv.innerHTML = `<div class="bubble" style="border-color:#ef4444;color:#fca5a5;">Error: ${escapeHtml(err.message)}</div>`;
  } finally {
    sendBtn.disabled = false;
    inputEl.focus();
  }
}

document.getElementById("composer").addEventListener("submit", (e) => {
  e.preventDefault();
  sendMessage(inputEl.value);
});

document.querySelectorAll(".chip").forEach((ch) => {
  ch.addEventListener("click", () => sendMessage(ch.dataset.q));
});

resetBtn.addEventListener("click", async () => {
  await fetch("/api/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId }),
  });
  sessionId = "s_" + Math.random().toString(36).slice(2, 10);
  chatEl.innerHTML = `<div class="msg bot"><div class="bubble">Chat di-reset. Silakan tanya rute baru!</div></div>`;
  clearMapOverlays();
  hudHeading.textContent = "Jabodetabek Offline Map";
  hudSub.textContent = "Ask a route to draw road-following TransJakarta corridors & transfers.";
  hudOpts.innerHTML = "";
  hudLegend.innerHTML = "";
  inputEl.focus();
});

fetch("/api/health").then(r => r.json()).then(d => {
  badgeEl.textContent = `${d.model} (${d.size_mb} MB)`;
}).catch(() => {
  badgeEl.textContent = "offline";
});
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Split-screen Chat + Offline Map UI for TransJakarta Offline AI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8099)
    parser.add_argument("--llama-port", type=int, default=8091)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--quant", choices=["q4", "q8"], default="q4")
    parser.add_argument("--base", action="store_true", help="Use base un-finetuned model instead of fine-tuned")
    parser.add_argument("--cpu", action="store_true", help="Run llama-server on CPU")
    args = parser.parse_args()

    if args.model_path:
        model_path = args.model_path
    elif args.base:
        model_path = MODEL_Q4 if args.quant == "q4" else MODEL_Q8
    else:
        model_path = FINETUNED_Q4 if args.quant == "q4" else FINETUNED_Q8

    router = TJRouter(args.db)
    llama = LlamaServerManager(model_path, port=args.llama_port, cpu=args.cpu)
    print(f"Starting llama-server ({model_path.name}) on port {args.llama_port} ...", flush=True)
    api_url = llama.start()
    print(f"llama-server ready at {api_url}", flush=True)

    sessions: dict[str, list[dict]] = {}
    lock = threading.Lock()
    size_mb = round(model_path.stat().st_size / (1024 * 1024))
    pmtiles_mb = round(PMTILES_FILE.stat().st_size / (1024 * 1024), 1) if PMTILES_FILE.exists() else 0.0

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _serve_file_range(self, file_path: Path, ctype: str, head_only: bool = False) -> None:
            if not file_path.exists() or not file_path.is_file():
                self.send_error(404)
                return
            total = file_path.stat().st_size
            rng = self.headers.get("Range")
            if rng:
                m = re.match(r"bytes=(\d+)-(\d*)", rng.strip())
                if not m:
                    self.send_error(416)
                    return
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else total - 1
                end = min(end, total - 1)
                if start > end or start >= total:
                    self.send_error(416)
                    return
                length = end - start + 1
                self.send_response(206)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Content-Length", str(length))
                self.send_header("Cache-Control", "public, max-age=86400")
                self.end_headers()
                if not head_only:
                    with file_path.open("rb") as f:
                        f.seek(start)
                        remaining = length
                        while remaining > 0:
                            chunk = f.read(min(65536, remaining))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
                return

            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(total))
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
            if not head_only:
                with file_path.open("rb") as f:
                    while True:
                        chunk = f.read(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)

        def _serve_static(self, rel_path: str, head_only: bool = False) -> None:
            rel = urllib.parse.unquote(rel_path).lstrip("/")
            target = (STATIC_DIR / rel).resolve()
            if not target.is_relative_to(STATIC_DIR.resolve()):
                self.send_error(403)
                return
            if not target.exists():
                # Gracefully return empty protobuf for unbundled non-Latin Unicode glyph ranges
                if rel.startswith("fonts/") and rel.endswith(".pbf"):
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-protobuf")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_error(404)
                return
            ctype, _ = mimetypes.guess_type(str(target))
            if target.suffix == ".pbf":
                ctype = "application/x-protobuf"
            elif target.suffix == ".js":
                ctype = "application/javascript; charset=utf-8"
            elif target.suffix == ".css":
                ctype = "text/css; charset=utf-8"
            elif target.suffix == ".json":
                ctype = "application/json; charset=utf-8"
            self._serve_file_range(target, ctype or "application/octet-stream", head_only=head_only)

        def do_HEAD(self):
            path = urllib.parse.urlparse(self.path).path
            if path == "/maps/jakarta.pmtiles":
                self._serve_file_range(PMTILES_FILE, "application/octet-stream", head_only=True)
                return
            if path.startswith("/static/"):
                self._serve_static(path[len("/static/"):], head_only=True)
                return
            self.send_error(404)

        def do_GET(self):
            path = urllib.parse.urlparse(self.path).path
            if path in ("/", "/index.html"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            if path == "/api/health":
                self._send_json(200, {
                    "status": "ok",
                    "model": model_path.name,
                    "size_mb": size_mb,
                    "pmtiles_mb": pmtiles_mb,
                    "offline_map": PMTILES_FILE.exists(),
                    "finetuned": not args.base,
                })
                return
            if path == "/maps/jakarta.pmtiles":
                self._serve_file_range(PMTILES_FILE, "application/octet-stream", head_only=False)
                return
            if path.startswith("/static/"):
                self._serve_static(path[len("/static/"):], head_only=False)
                return
            self.send_error(404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8", errors="replace") if length else "{}"
            try:
                data = json.loads(body)
            except Exception:
                self._send_json(400, {"error": "Invalid JSON"})
                return

            if self.path == "/api/reset":
                sid = str(data.get("session_id", "default"))
                with lock:
                    sessions.pop(sid, None)
                self._send_json(200, {"status": "ok"})
                return

            if self.path == "/api/chat":
                sid = str(data.get("session_id", "default"))
                msg = str(data.get("message", "")).strip()
                time_override = data.get("time") or None
                auto_tool = bool(data.get("auto_tool", True))
                if not msg:
                    self._send_json(400, {"error": "Empty message"})
                    return
                with lock:
                    history = sessions.get(sid)
                    agent = TJAssistant(
                        router,
                        api_url,
                        default_time=time_override,
                        debug=False,
                        force_first_tool=not auto_tool,
                    )
                    try:
                        out = agent.ask(msg, history=history)
                        sessions[sid] = out["history"]
                    except Exception as e:
                        self._send_json(500, {"error": str(e)})
                        return

                tcs_out = []
                map_data = None
                for tc in out["tool_calls"]:
                    tcs_out.append({
                        "name": tc["name"],
                        "args": tc["args"],
                        "router_ms": tc["router_ms"],
                        "llm_view": format_tool_for_llm(tc["name"], tc["result"]),
                    })
                    mp = router.build_map_payload(tc["name"], tc["result"])
                    if mp:
                        map_data = mp

                self._send_json(200, {
                    "reply": out["reply"],
                    "llm_ms": out["llm_ms"],
                    "router_ms": out["router_ms"],
                    "tool_calls": tcs_out,
                    "map_data": map_data,
                })
                return

            self.send_error(404)

    class ReusableHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

    httpd = ReusableHTTPServer((args.host, args.port), Handler)

    def shutdown_handler(*_):
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)

    print(f"Chat + Offline Map UI running at http://{args.host}:{args.port} (Ctrl+C to stop)", flush=True)
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        llama.stop()


if __name__ == "__main__":
    main()
