#!/usr/bin/env python3
"""Publish modular incremental AI model artifacts (frozen base + LoRA delta + Medusa delta).

- Frozen base GGUF (`qwen35-0.8b-base-Q4_K_M.gguf`, 517 MB) is uploaded ONCE to Hugging Face.
- Tiny incremental updates (`jak_lora_vN.gguf.gz` ~19 MB, `jak_medusa_vN.bin.gz` ~11 MB,
  and `ai_manifest.json`) are published to the rolling `ai-latest` GitHub Release AND mirrored to HF.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

HF_REPO = "sebekblessing/jakoffline-qwen3.5-0.8b"
GH_REPO = "adiirfan/jakoffline-rs"
GH_TAG = "ai-latest"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_gz(src: Path) -> Path:
    gz = src.with_suffix(src.suffix + ".gz")
    if not gz.is_file() or gz.stat().st_mtime < src.stat().st_mtime:
        with src.open("rb") as fin, gzip.open(gz, "wb", compresslevel=9) as fout:
            shutil.copyfileobj(fin, fout, length=1 << 20)
    return gz


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--lora", type=Path, required=True)
    ap.add_argument("--medusa", type=Path, required=True)
    ap.add_argument("--version", type=str, default="v4")
    ap.add_argument("--upload-base-hf", action="store_true", help="Upload frozen base GGUF to Hugging Face")
    ap.add_argument("--publish", action="store_true", help="Publish manifest + deltas to GitHub ai-latest & HF")
    ap.add_argument("--out-manifest", type=Path, default=Path("/tmp/ai_manifest.json"))
    args = ap.parse_args()

    lora_gz = ensure_gz(args.lora)
    medusa_gz = ensure_gz(args.medusa)

    base_sha = sha256_file(args.base)
    lora_sha = sha256_file(args.lora)
    medusa_sha = sha256_file(args.medusa)

    lora_asset = f"jak_lora_{args.version}.gguf.gz"
    medusa_asset = f"jak_medusa_{args.version}.bin.gz"
    base_name = args.base.name

    manifest = {
        "schema_version": 1,
        "adapter_version": args.version,
        "built_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_gguf": {
            "filename": "qwen35-0.8b-base-Q4_K_M.gguf",
            "version": "base-qwen35-0.8b",
            "size": args.base.stat().st_size,
            "gz_size": 0,
            "sha256": base_sha,
            "url": f"https://github.com/{GH_REPO}/releases/download/{GH_TAG}/{base_name}",
            "fallback_url": f"https://huggingface.co/{HF_REPO}/resolve/main/{base_name}",
            "gzipped": False,
        },
        "lora_gguf": {
            "filename": "jak_lora.gguf",
            "version": args.version,
            "size": args.lora.stat().st_size,
            "gz_size": lora_gz.stat().st_size,
            "sha256": lora_sha,
            "url": f"https://github.com/{GH_REPO}/releases/download/{GH_TAG}/{lora_asset}",
            "fallback_url": f"https://huggingface.co/{HF_REPO}/resolve/main/{lora_asset}",
            "gzipped": True,
        },
        "medusa_bin": {
            "filename": "jak_medusa_v4.bin",
            "version": args.version,
            "size": args.medusa.stat().st_size,
            "gz_size": medusa_gz.stat().st_size,
            "sha256": medusa_sha,
            "url": f"https://github.com/{GH_REPO}/releases/download/{GH_TAG}/{medusa_asset}",
            "fallback_url": f"https://huggingface.co/{HF_REPO}/resolve/main/{medusa_asset}",
            "gzipped": True,
        },
    }

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote manifest -> {args.out_manifest}")
    print(json.dumps(manifest, indent=2))

    if args.publish:
        token = subprocess.check_output(["gh", "auth", "token", "--user", "adiirfan"], text=True).strip()
        env = dict(os.environ, GH_TOKEN=token)
        # Ensure rolling ai-latest release exists
        chk = subprocess.run(
            ["gh", "release", "view", GH_TAG, "--repo", GH_REPO],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if chk.returncode != 0:
            subprocess.check_call(
                [
                    "gh",
                    "release",
                    "create",
                    GH_TAG,
                    "--repo",
                    GH_REPO,
                    "--title",
                    "Incremental AI Model Deltas (Rolling)",
                    "--notes",
                    "Frozen Qwen3.5-0.8B base GGUF (downloaded once) + rolling incremental LoRA (~19 MB) and Medusa (~11 MB) OTA adapter updates.",
                ],
                env=env,
            )
        # Stage exact asset names and upload with --clobber
        stage = Path("/tmp/ai_ota_stage")
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True)
        assets = [
            (lora_gz, lora_asset),
            (medusa_gz, medusa_asset),
            (args.out_manifest, "ai_manifest.json"),
        ]
        if args.upload_base_hf:
            assets.insert(0, (args.base, base_name))
        upload_paths = []
        for src_p, dst_name in assets:
            dst_p = stage / dst_name
            if src_p.stat().st_size > 100_000_000:
                os.symlink(src_p, dst_p)
            else:
                shutil.copy2(src_p, dst_p)
            upload_paths.append(str(dst_p))
        subprocess.check_call(
            [
                "gh",
                "release",
                "upload",
                GH_TAG,
                *upload_paths,
                "--repo",
                GH_REPO,
                "--clobber",
            ],
            env=env,
        )
        print(f"Published incremental AI deltas ({args.version}) to GitHub release {GH_TAG}!")

    # Optional HF mirror when token is available
    hf_tok = os.environ.get("HF_TOKEN")
    if hf_tok and (args.upload_base_hf or args.publish):
        from huggingface_hub import HfApi

        api = HfApi(token=hf_tok)
        if args.upload_base_hf:
            api.upload_file(path_or_fileobj=str(args.base), path_in_repo=base_name, repo_id=HF_REPO, repo_type="model")
        if args.publish:
            for local_p, repo_p in [(lora_gz, lora_asset), (medusa_gz, medusa_asset), (args.out_manifest, "ai_manifest.json")]:
                api.upload_file(path_or_fileobj=str(local_p), path_in_repo=repo_p, repo_id=HF_REPO, repo_type="model")


if __name__ == "__main__":
    main()
