#!/usr/bin/env python3
"""Download and bundle 100% offline map assets for Greater Jakarta (Jabodetabek):
- data/jakarta.pmtiles (clipped from latest Protomaps build, z0-z14)
- static/maplibre-gl.js, static/maplibre-gl.css
- static/pmtiles.js, static/protomaps-basemaps.js
- static/sprites/dark{,@2x}.{json,png}
- static/fonts/Noto Sans {Regular,Medium,Italic}/*.pbf
"""

import json
import os
import shutil
import stat
import subprocess
import tarfile
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"

# Jabodetabek bounding box: PIK 2 / Soetta / Tangerang / South Tangerang / Depok / Bekasi / Jakarta Bay
JABODETABEK_BBOX = "106.50,-6.50,107.12,-5.96"
MAX_ZOOM = 14


def download(url: str, dest: Path, force: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "tj-offline-poc/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    dest.write_bytes(data)
    label = dest.relative_to(BASE_DIR) if dest.is_relative_to(BASE_DIR) else dest.name
    print(f"  saved {label} ({len(data)/1024:.1f} KB)")


def get_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "tj-offline-poc/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ensure_pmtiles_bin(bin_path: Path) -> Path:
    if bin_path.exists() and os.access(bin_path, os.X_OK):
        return bin_path
    print("Fetching latest go-pmtiles Linux x86_64 binary...")
    rel = get_json("https://api.github.com/repos/protomaps/go-pmtiles/releases/latest")
    asset_url = None
    for a in rel.get("assets", []):
        name = a["name"].lower()
        if "linux" in name and ("x86_64" in name or "amd64" in name) and name.endswith(".tar.gz"):
            asset_url = a["browser_download_url"]
            break
    if not asset_url:
        raise RuntimeError("Could not find Linux x86_64 go-pmtiles release asset")
    with tempfile.TemporaryDirectory() as td:
        tgz = Path(td) / "pmtiles.tar.gz"
        download(asset_url, tgz, force=True)
        with tarfile.open(tgz, "r:gz") as tf:
            for member in tf.getmembers():
                if member.name.endswith("pmtiles") and member.isfile():
                    bin_path.parent.mkdir(parents=True, exist_ok=True)
                    with tf.extractfile(member) as src, bin_path.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    bin_path.chmod(bin_path.stat().st_mode | stat.S_IEXEC)
                    print(f"  installed {bin_path}")
                    return bin_path
    raise RuntimeError("pmtiles binary not found inside tarball")


def extract_jakarta_pmtiles(pmtiles_bin: Path, out_file: Path) -> None:
    if out_file.exists() and out_file.stat().st_size > 1_000_000:
        print(f"Using cached {out_file} ({out_file.stat().st_size/1024**2:.1f} MB)")
        return
    builds = get_json("https://build-metadata.protomaps.dev/builds.json")
    latest = builds[-1]["key"]
    src_url = f"https://build.protomaps.com/{latest}"
    print(f"Extracting Jabodetabek ({JABODETABEK_BBOX}, z0-{MAX_ZOOM}) from {src_url} ...")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_file.with_suffix(".pmtiles.tmp")
    if tmp_out.exists():
        tmp_out.unlink()
    cmd = [
        str(pmtiles_bin),
        "extract",
        src_url,
        str(tmp_out),
        f"--bbox={JABODETABEK_BBOX}",
        f"--maxzoom={MAX_ZOOM}",
    ]
    subprocess.run(cmd, check=True)
    tmp_out.rename(out_file)
    print(f"Saved {out_file} ({out_file.stat().st_size/1024**2:.2f} MB)")


def fetch_js_css_sprites_fonts() -> None:
    print("Fetching local MapLibre GL, PMTiles, and Protomaps dark theme JS/CSS...")
    download("https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js", STATIC_DIR / "maplibre-gl.js")
    download("https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css", STATIC_DIR / "maplibre-gl.css")
    download("https://unpkg.com/pmtiles@3.2.1/dist/pmtiles.js", STATIC_DIR / "pmtiles.js")
    # Protomaps basemaps UMD bundle (exports global `protomaps_themes_base` or `basemaps`)
    for url in [
        "https://unpkg.com/@protomaps/basemaps@5.4.0/dist/basemaps.min.js",
        "https://unpkg.com/@protomaps/basemaps@4.4.0/dist/basemaps.min.js",
        "https://unpkg.com/@protomaps/basemaps@5/dist/basemaps.js",
    ]:
        try:
            download(url, STATIC_DIR / "protomaps-basemaps.js")
            break
        except Exception as e:
            print(f"  retry basemaps url ({url}): {e}")

    print("Fetching local dark sprites (v4)...")
    sprite_base = "https://raw.githubusercontent.com/protomaps/basemaps-assets/main/sprites/v4"
    for fname in ["dark.json", "dark.png", "dark@2x.json", "dark@2x.png"]:
        try:
            download(f"{sprite_base}/{fname}", STATIC_DIR / "sprites" / fname)
        except Exception as e:
            print(f"  sprite skip {fname}: {e}")

    print("Fetching local Noto Sans PBF font glyphs (Latin/Indonesian/punctuation ranges)...")
    font_base = "https://raw.githubusercontent.com/protomaps/basemaps-assets/main/fonts"
    ranges = ["0-255.pbf", "256-511.pbf", "512-767.pbf", "8192-8447.pbf"]
    for font in ["Noto Sans Regular", "Noto Sans Medium", "Noto Sans Italic"]:
        qfont = urllib.parse.quote(font)
        for rg in ranges:
            try:
                download(f"{font_base}/{qfont}/{rg}", STATIC_DIR / "fonts" / font / rg)
            except Exception as e:
                print(f"  font skip {font}/{rg}: {e}")


def main() -> None:
    pmtiles_bin = ensure_pmtiles_bin(DATA_DIR / "bin" / "pmtiles")
    extract_jakarta_pmtiles(pmtiles_bin, DATA_DIR / "jakarta.pmtiles")
    fetch_js_css_sprites_fonts()
    print("\nAll offline map assets ready!")


if __name__ == "__main__":
    main()
