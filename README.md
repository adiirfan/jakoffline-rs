# JakOffline (`jakoffline-rs`)

A **100% offline** Jakarta & Jabodetabek multi-modal transit assistant and turn-by-turn voice navigator built in pure Rust (`wgpu 30` + `holo-glass`), pairing a deterministic SQLite **RAPTOR** transit router with an on-device fine-tuned **Qwen3.5-0.8B** model (`llama.cpp`) and an offline **PMTiles** vector map.

Works with **zero internet connection** across **Android**, **iOS**, and **Linux Desktop**.

---

## Features

- **Multi-Modal Jabodetabek Routing (RAPTOR)**
  - **TransJakarta** (BRT, Non-BRT, Angkutan Umum Integrasi, Mikrotrans/JakLingko, Transjabodetabek, Royaltrans, Rusun, Bus Wisata) + **MRT Jakarta** + **LRT Jakarta** + **LRT Jabodebek** + **KRL Commuter Line** + **KA Bandara**.
  - Respects real transfer rules (in-halte free BRT transfers vs. tap-out/tap-in cross-mode transfers, Blok M bay tap-out rules, JakLingko integrated fare capping, active time-of-day schedules in WIB, and typo-tolerant fuzzy stop/POI matching).
  - Supports **Cheaper**, **Bus Only**, **Other Route** (diversified alternatives), and **Reverse** filters.
- **On-Device Fine-Tuned LLM (`Qwen3.5-0.8B`)**
  - Embedded static `llama.cpp` inference with static system-prompt KV prefix caching and structured tool-call acceleration.
  - Hardware acceleration: **Apple Metal** on iPhone/iPad (`~150–170 ms/turn` on iPhone 18 Pro Max), **Vulkan 1.2+** or **ARMv8.2 CPU+FP16** on Android (`~2.1–2.8 s/turn` on Snapdragon 845).
  - Natural casual Indonesian & English conversational follow-ups (*"kalo pulangnya gimana?"*, *"yang lebih murah?"*, *"bus only"*).
- **Offline Vector Map (`wgpu` + `PMTiles`)**
  - Pure-Rust MVT tile decoder and `tiny-skia` rasterizer uploaded to a `wgpu` texture atlas with AMOLED Black and Pure White themes.
  - Smooth pan, pinch-to-zoom, live offline GPS dot, and interactive multi-option route highlighting.
- **100% Offline Street-Level Turn-by-Turn Voice Navigation (`0 MB` extra)**
  - Builds a walkable street graph on-the-fly directly from the bundled `z=14` `roads` layer in `jakarta.pmtiles` (`~8–14 ms` A\* search with real Jakarta street names).
  - Live GPS + compass heading, automatic off-route rerouting, blue dashed street path, floating turn-by-turn banner (`Voice`/`Mute`/`Stop`), and native offline TTS (`AVSpeechSynthesizer` on iOS, `android.speech.tts.TextToSpeech` on Android, `spd-say` on Linux).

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

Apache-2.0
