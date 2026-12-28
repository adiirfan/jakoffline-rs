# JakOffline (`jakoffline-rs`)

A **100% offline** Jakarta & Jabodetabek multi-modal transit assistant and turn-by-turn voice navigator built in pure Rust (`wgpu 30` + `holo-glass`), pairing a deterministic SQLite **RAPTOR** transit router with an on-device fine-tuned **Qwen3.5-0.8B** model (`llama.cpp`) and an offline **PMTiles** vector map.

Works with **zero internet connection** across **Android**, **iOS**, and **Linux Desktop**.

---

## Features

- **Multi-Modal Jabodetabek Routing (RAPTOR)**
  - **TransJakarta** (BRT, Non-BRT, Angkutan Umum Integrasi, Mikrotrans/JakLingko, Transjabodetabek, Royaltrans, Rusun, Bus Wisata) + **MRT Jakarta** + **LRT Jakarta** + **LRT Jabodebek** + **KRL Commuter Line** + **KA Bandara**.
  - Respects real transfer rules (in-halte free BRT transfers vs. tap-out/tap-in cross-mode transfers, Blok M bay tap-out rules, JakLingko integrated fare capping, active time-of-day schedules in WIB, and typo-tolerant fuzzy stop/POI matching).
  - **Parallel Feeder Discovery**: surfaces equivalent buses sharing a corridor both as options and inline (`or 3F, 9, 9E`).
  - **Seat-First Early Boarding (`Seat` filter & chat)**: shifts transfers on long trunk lines closer to their origin terminus (e.g., boarding `T31` at **ASEAN/CSW `#2`** or **Blok M `#1`** instead of crowded mid-route stops).
  - **Multi-Stop Chained Trips**: plan 3–4 stop trips in a single message (e.g., *"dari PIK terus ke Velbak terus ke Manggarai"*).
  - Supports **Other**, **Cheaper**, **Bus Only**, **Seat**, and **Reverse** filter pills.
- **On-Device Fine-Tuned LLM (`Qwen3.5-0.8B` LoRA v3)**
  - Embedded static `llama.cpp` inference with static system-prompt KV prefix caching and structured tool-call acceleration.
  - Fine-tuned on 3,321 Jakarta transit examples (single-route, multi-stop, Seat-First, GPS-origin, follow-ups, typos/slang).
  - Hardware acceleration: **Apple Metal** on iPhone/iPad, **Vulkan 1.2+** on Linux Desktop, and **ARMv8.2 CPU+FP16** on Android.
- **Full-Screen Google Maps–Style Navigation Mode & Saved Trips**
  - Save any route for persistent trip guidance across app restarts with turn-by-turn offline voice (`AVSpeechSynthesizer` / Android `TextToSpeech` / `spd-say`), Heading-Up / North-Up map rotation, directional facing cone, and 60–120 FPS zoom/pan performance.
  - Builds walkable street paths directly from the bundled `z=14` `roads` layer in `jakarta.pmtiles` (`0 MB` extra).
- **Automated 6-Hour OTA Transit Database Updates (`DB` HUD)**
  - GitHub Actions rebuilds `tj_offline.db.gz` (~3 MB) every 6 hours into the rolling [`db-latest`](https://github.com/adiirfan/jakoffline-rs/releases/tag/db-latest) release; apps auto-update on a user-chosen interval (`Off / 6h / 12h / 24h / 7d`) and hot-reload with zero app reinstall needed.

---

## Pre-Trained Model, LoRA & Dataset (Hugging Face)

- **Merged & Quantized GGUF (`Q4_K_M`)**: [sebekblessing/jakoffline-qwen3.5-0.8b](https://huggingface.co/sebekblessing/jakoffline-qwen3.5-0.8b)
- **LoRA Adapter**: [sebekblessing/jakoffline-qwen3.5-0.8b-lora](https://huggingface.co/sebekblessing/jakoffline-qwen3.5-0.8b-lora)
- **Training Dataset**: [sebekblessing/jakoffline-jakarta-transit-dataset](https://huggingface.co/datasets/sebekblessing/jakoffline-jakarta-transit-dataset)

---

## Workspace Layout

| Path | Description |
| --- | --- |
| `crates/router` | Pure-Rust SQLite GTFS loader, fuzzy/alias resolver, and multi-modal RAPTOR transit router |
| `crates/map` | Pure-Rust PMTiles/MVT vector map renderer + `walk.rs` offline street A\* router & `WalkNavigator` |
| `crates/llm` | On-device `llama.cpp` C++ bridge (`cpp/jak_llama.cpp`) with prefix caching + conversational tool loop |
| `crates/ui` | Shared `holo-glass` chat-first UI, map HUD, route cards, and turn-by-turn navigation banner |
| `crates/desktop` | Linux Desktop `winit` + `wgpu` shell (supports `--shot`, `--gps`, `--walk`, `--query`) |
| `crates/android` + `android/` | Android JNI + Kotlin `SurfaceView` shell, inline composer, offline GPS, compass, and `TextToSpeech` |
| `crates/ios` + `tools/bundle-ios.sh` | iOS `UIKit` + `CAMetalLayer` shell, inline `UITextField`, `CoreLocation` GPS/heading, and `AVSpeechSynthesizer` |
| `training/` | Python GTFS DB builder (`build_db.py`), PMTiles fetcher (`fetch_map_assets.py`), dataset generator (`gen_dataset.py`), LoRA trainer (`train_lora.py`), and web prototype (`chat_ui.py`) |

---

## Offline Data Assets

Place or generate the three offline runtime assets (not tracked in Git due to size):

1. **`tj_offline.db`** (~11 MB): built via `python3 training/build_db.py` from TransJakarta GTFS + Jabodetabek rail & POI tables.
2. **`jakarta.pmtiles`** (~29 MB): fetched via `python3 training/fetch_map_assets.py` (Protomaps Jabodetabek extract, `z0–z14`).
3. **`tj-qwen35-0.8b-Q4_K_M.gguf`** (~505 MB): download from [sebekblessing/jakoffline-qwen3.5-0.8b](https://huggingface.co/sebekblessing/jakoffline-qwen3.5-0.8b).

For embedded `llama.cpp` static linking, set `JAK_LLAMA_SRC` (path to `llama.cpp` source) and `JAK_LLAMA_BUILD` (or place CMake static builds under `third_party/llama-build-{linux,android,ios-device,ios-sim}`). Without them, the workspace still compiles cleanly and uses the deterministic router or an optional `--llama-url` HTTP server.

---

## Building

### Linux Desktop
```bash
cargo build --release -p jak-desktop --bin jak-desktop
./target/release/jak-desktop \
  --db data/tj_offline.db \
  --pmtiles data/jakarta.pmtiles \
  --model data/tj-qwen35-0.8b-Q4_K_M.gguf
```

### Android (ARM64)
Place `tj_offline.db` and `jakarta.pmtiles` in `android/app/src/main/assets/` (and push `tj-qwen35-0.8b-Q4_K_M.gguf` to the app's external files dir or bundle it), then:
```bash
cargo ndk -t arm64-v8a -P 26 -o android/app/src/main/jniLibs build --release -p jak-android
bash ./android/gradlew -p android assembleDebug
```

### iOS (Device & Simulator on macOS)
Place `tj_offline.db`, `jakarta.pmtiles`, and `tj-qwen35-0.8b-Q4_K_M.gguf` in `data/` (or set `JAK_DATA_DIR`), then:
```bash
bash tools/bundle-ios.sh device   # -> target/ios/device/JakOffline.app
bash tools/bundle-ios.sh sim      # -> target/ios/sim/JakOffline.app
```

---

## License

- **Source Code (`jakoffline-rs`)**: Licensed under the **[GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE)** — Copyright (c) 2026 Adi Irfan. Anyone who modifies, redistributes, or operates a modified version as a service must release the complete corresponding source code under AGPL-3.0.
- **Fine-Tuned Model Weights, LoRA Adapters & Training Dataset** ([Hugging Face](https://huggingface.co/sebekblessing)): Licensed under **[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)** (**Non-Commercial, Share-Alike**) — personal, academic, and non-commercial use only; commercial use is prohibited without a separate license from the author.
- **Commercial Licensing**: For commercial rights or proprietary licensing of the app, router, model weights, or dataset, please contact the author directly.
- **Third-Party Components**: Base model weights `Qwen3.5-0.8B` (Apache-2.0), `llama.cpp` (MIT), map vector data © OpenStreetMap contributors / Protomaps (ODbL) & Overture Maps Foundation (CDLA-Permissive-2.0), and official Jakarta public transit GTFS schedules.
