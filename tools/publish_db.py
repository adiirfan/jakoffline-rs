#!/usr/bin/env python3
"""Download latest TransJakarta GTFS, compile & validate tj_offline.db, and emit OTA release artifacts.

Used by `.github/workflows/update-db.yml` (runs every 6 hours) to publish:
  - tj_offline.db.gz  (~3.4 MB gzipped SQLite DB for fast mobile OTA download)
  - tj_offline.db     (raw SQLite DB fallback)
  - db_manifest.json  (SHA-256, build timestamp, counts, download URLs)
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

GTFS_URL = "https://gtfs.transjakarta.co.id/files/file_gtfs.zip"
DEFAULT_REPO = "adiirfan/jakoffline-rs"
RELEASE_TAG = "db-latest"

ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = ROOT / "training"
BUILDER_FILES = [
    TRAINING_DIR / "build_db.py",
    TRAINING_DIR / "pois_jakarta.py",
    TRAINING_DIR / "rail_jakarta.py",
    ROOT / "tools" / "build_jakarta_pois.py",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def builder_hash() -> str:
    h = hashlib.sha256()
    for p in BUILDER_FILES:
        h.update(p.name.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def download_gtfs_with_retry(dst: Path, retries: int = 3) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            print(f"[publish_db] Downloading {GTFS_URL} (attempt {attempt}/{retries})...")
            req = urllib.request.Request(
                GTFS_URL,
                headers={
                    "User-Agent": "Mozilla/5.0 (compatible; JakOffline-DB-Updater/1.0)",
                    "Accept": "application/zip, */*",
                },
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = resp.read()
            if len(data) < 200_000:
                raise RuntimeError(f"GTFS download too small: {len(data)} bytes")
            tmp = dst.with_suffix(".zip.tmp")
            tmp.write_bytes(data)
            with zipfile.ZipFile(tmp) as zf:
                names = set(zf.namelist())
                for req_file in ("stops.txt", "routes.txt", "trips.txt", "stop_times.txt"):
                    if req_file not in names:
                        raise RuntimeError(f"GTFS zip missing {req_file}")
            tmp.replace(dst)
            print(f"[publish_db] Validated GTFS zip: {len(data):,} bytes")
            return
        except Exception as e:
            last_err = e
            print(f"[publish_db] Attempt {attempt} failed: {e}", file=sys.stderr)
            if attempt < retries:
                time.sleep(attempt * 5)
    raise RuntimeError(f"Failed to download valid GTFS zip: {last_err}")


def validate_db(db_path: Path) -> dict[str, int]:
    conn = sqlite3.connect(str(db_path))
    try:
        chk = conn.execute("PRAGMA integrity_check").fetchone()
        if not chk or chk[0] != "ok":
            raise RuntimeError(f"SQLite integrity_check failed: {chk}")

        counts = {}
        for tbl in ("stops", "routes", "trips", "trip_stops", "transfers", "pois"):
            counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
        has_gaz = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='gazetteer_pois'"
        ).fetchone()[0]
        counts["gazetteer_pois"] = (
            int(conn.execute("SELECT COUNT(*) FROM gazetteer_pois").fetchone()[0]) if has_gaz else 0
        )

        if counts["stops"] < 2000:
            raise RuntimeError(f"Too few stops: {counts['stops']}")
        if counts["routes"] < 150:
            raise RuntimeError(f"Too few routes: {counts['routes']}")
        if counts["trips"] < 500:
            raise RuntimeError(f"Too few trips: {counts['trips']}")
        if counts["pois"] < 50:
            raise RuntimeError(f"Too few POIs: {counts['pois']}")

        # Sanity-check core stops exist
        for needle in ("Layur", "PIK 2", "Blok M"):
            row = conn.execute(
                "SELECT name FROM stops WHERE name LIKE ? LIMIT 1", (f"%{needle}%",)
            ).fetchone()
            if not row:
                raise RuntimeError(f"Sanity check failed: stop matching '{needle}' not found")
        return counts
    finally:
        conn.close()


def write_github_output(kv: dict[str, str]) -> None:
    out_file = os.environ.get("GITHUB_OUTPUT")
    if not out_file:
        return
    with open(out_file, "a", encoding="utf-8") as f:
        for k, v in kv.items():
            f.write(f"{k}={v}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & package JakOffline OTA database release.")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/jakoffline-db-release"))
    parser.add_argument("--repo", type=str, default=os.environ.get("GITHUB_REPOSITORY", DEFAULT_REPO))
    parser.add_argument("--prev-manifest", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--reuse-zip", type=Path, default=None, help="Skip download and use existing zip")
    parser.add_argument("--poi-cache", type=Path, default=None, help="Optional cached jakarta_pois_cache.tsv.gz")
    parser.add_argument("--refresh-pois", action="store_true", help="Refresh Jabodetabek POI gazetteer from Overture + OSM")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = args.reuse_zip if args.reuse_zip else (out_dir / "file_gtfs.zip")
    if not args.reuse_zip:
        download_gtfs_with_retry(zip_path)

    gtfs_sha = sha256_file(zip_path)
    b_sha = builder_hash()

    prev = {}
    if args.prev_manifest and args.prev_manifest.is_file():
        try:
            prev = json.loads(args.prev_manifest.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[publish_db] Ignoring unreadable prev manifest: {e}", file=sys.stderr)

    if (
        not args.force
        and prev.get("gtfs_sha256") == gtfs_sha
        and prev.get("builder_sha256") == b_sha
        and prev.get("schema_version") == 1
    ):
        print(f"[publish_db] No upstream GTFS or builder change (gtfs={gtfs_sha[:12]}). Skipping publish.")
        write_github_output({"changed": "false", "gtfs_sha256": gtfs_sha})
        return

    db_path = out_dir / "tj_offline.db"
    if db_path.exists():
        db_path.unlink()

    cmd = [sys.executable, str(TRAINING_DIR / "build_db.py"), "--zip", str(zip_path), "--db", str(db_path)]
    print(f"[publish_db] Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=str(TRAINING_DIR))

    # Merge Jabodetabek Overture + OSM POI gazetteer (110K POIs, FTS5 indexed in <1s from cache)
    poi_script = ROOT / "tools" / "build_jakarta_pois.py"
    out_poi_cache = out_dir / "jakarta_pois_cache.tsv.gz"
    if poi_script.is_file():
        poi_cmd = [sys.executable, str(poi_script), "--db", str(db_path), "--cache", str(out_poi_cache)]
        if args.poi_cache and args.poi_cache.is_file() and not args.refresh_pois:
            poi_cmd.extend(["--from-cache", str(args.poi_cache)])
            shutil.copy2(args.poi_cache, out_poi_cache)
        else:
            poi_cmd.append("--add-osm-buildings")
            pm = ROOT / "android" / "app" / "src" / "main" / "assets" / "jakarta.pmtiles"
            if pm.is_file():
                poi_cmd.extend(["--pmtiles", str(pm)])
        print(f"[publish_db] Merging POI gazetteer: {' '.join(poi_cmd)}")
        subprocess.run(poi_cmd, check=True)

    counts = validate_db(db_path)
    db_sha = sha256_file(db_path)
    db_size = db_path.stat().st_size

    gz_path = out_dir / "tj_offline.db.gz"
    print(f"[publish_db] Compressing {db_path.name} ({db_size:,} bytes) -> {gz_path.name}...")
    with db_path.open("rb") as src, gzip.open(gz_path, "wb", compresslevel=9) as dst:
        shutil.copyfileobj(src, dst, length=1 << 20)
    gz_size = gz_path.stat().st_size
    gz_sha = sha256_file(gz_path)

    built_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    base_url = f"https://github.com/{args.repo}/releases/download/{RELEASE_TAG}"
    manifest = {
        "schema_version": 1,
        "built_at_utc": built_at,
        "source_url": GTFS_URL,
        "gtfs_sha256": gtfs_sha,
        "builder_sha256": b_sha,
        "db_sha256": db_sha,
        "gz_sha256": gz_sha,
        "db_size": db_size,
        "gz_size": gz_size,
        "stops_count": counts["stops"],
        "routes_count": counts["routes"],
        "trips_count": counts["trips"],
        "pois_count": counts["pois"] + counts.get("gazetteer_pois", 0),
        "gazetteer_count": counts.get("gazetteer_pois", 0),
        "db_gz_url": f"{base_url}/tj_offline.db.gz",
        "db_url": f"{base_url}/tj_offline.db",
    }
    manifest_path = out_dir / "db_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"[publish_db] Ready! db={db_size/1e6:.2f} MB, gz={gz_size/1e6:.2f} MB, "
        f"stops={counts['stops']}, routes={counts['routes']}, sha={db_sha[:12]}"
    )
    write_github_output(
        {
            "changed": "true",
            "built_at_utc": built_at,
            "db_sha256": db_sha,
            "stops_count": str(counts["stops"]),
            "routes_count": str(counts["routes"]),
            "gazetteer_count": str(counts.get("gazetteer_pois", 0)),
            "gz_mb": f"{gz_size / 1e6:.2f}",
        }
    )


if __name__ == "__main__":
    main()
