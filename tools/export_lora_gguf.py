#!/usr/bin/env python3
"""Export a PyTorch LoRA checkpoint (lora_best_*.pt) to a native llama.cpp GGUF LoRA adapter.

Usage:
  /home/debian/ComfyUI/venv/bin/python tools/export_lora_gguf.py \
      --lora /path/to/lora_best_v4_compact.pt \
      --out /path/to/jak_lora_v4.gguf \
      --version v4 \
      --alpha 32.0 \
      --compact
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, "/home/debian/llama.cpp-latest/gguf-py")

import gguf
import numpy as np
import torch


MODULE_MAP = {
    "linear_attn.in_proj_qkv": "attn_qkv.weight",
    "linear_attn.in_proj_z": "attn_gate.weight",
    "linear_attn.out_proj": "ssm_out.weight",
    "mlp.down_proj": "ffn_down.weight",
    "mlp.gate_proj": "ffn_gate.weight",
    "mlp.up_proj": "ffn_up.weight",
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_lora(
    lora_pt: Path,
    out_gguf: Path,
    version: str,
    alpha: float,
    compact: bool,
    dtype_str: str = "f16",
) -> None:
    raw = torch.load(lora_pt, map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and "lora" in raw:
        sd = raw["lora"]
    else:
        sd = raw

    pairs: dict[str, dict[str, torch.Tensor]] = {}
    skipped = []
    for k, v in sd.items():
        parts = k.split(".")
        if "layers" not in parts:
            skipped.append(k)
            continue
        li = parts.index("layers")
        layer_idx = int(parts[li + 1])
        mod_path = ".".join(parts[li + 2 : -1])
        which = parts[-1]  # lora_A or lora_B
        gguf_suffix = MODULE_MAP.get(mod_path)
        if gguf_suffix is None:
            skipped.append(k)
            continue
        base_name = f"blk.{layer_idx}.{gguf_suffix}"
        pairs.setdefault(base_name, {})[which] = v

    if skipped:
        raise RuntimeError(f"Unmapped LoRA keys ({len(skipped)}): {skipped[:5]}")
    if not pairs:
        raise RuntimeError("No LoRA tensor pairs found in checkpoint")

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(out_gguf), arch="qwen35")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(alpha))
    writer.add_name(f"jak-lora-{version}" + ("-compact" if compact else ""))
    writer.add_string("jak.adapter.version", version)
    writer.add_bool("jak.compact", bool(compact))

    np_dtype = np.float16 if dtype_str == "f16" else np.float32
    gguf_type = gguf.GGMLQuantizationType.F16 if dtype_str == "f16" else gguf.GGMLQuantizationType.F32

    n_pairs = 0
    for base_name in sorted(pairs.keys()):
        ab = pairs[base_name]
        if "lora_A" not in ab or "lora_B" not in ab:
            raise RuntimeError(f"Incomplete LoRA pair for {base_name}")
        a = ab["lora_A"].detach().cpu().to(torch.float32).numpy().astype(np_dtype)
        b = ab["lora_B"].detach().cpu().to(torch.float32).numpy().astype(np_dtype)
        # Verify shapes: a is (r, in_features), b is (out_features, r)
        # In GGUF (reversed): a.ne = (in_features, r), b.ne = (r, out_features) -> a.ne[1] == b.ne[0] == r
        assert a.ndim == 2 and b.ndim == 2 and a.shape[0] == b.shape[1], (
            f"Bad shape for {base_name}: A={a.shape}, B={b.shape}"
        )
        writer.add_tensor(f"{base_name}.lora_a", a, raw_dtype=gguf_type)
        writer.add_tensor(f"{base_name}.lora_b", b, raw_dtype=gguf_type)
        n_pairs += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    gz_path = out_gguf.with_suffix(out_gguf.suffix + ".gz")
    with out_gguf.open("rb") as fin, gzip.open(gz_path, "wb", compresslevel=9) as fout:
        shutil.copyfileobj(fin, fout, length=1 << 20)

    print(
        f"Exported {n_pairs} LoRA pairs -> {out_gguf.name} "
        f"({out_gguf.stat().st_size / 1e6:.2f} MB raw, {gz_path.stat().st_size / 1e6:.2f} MB gz)"
    )
    print(f"  raw sha256: {sha256_file(out_gguf)}")
    print(f"  gz  sha256: {sha256_file(gz_path)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--version", type=str, default="v4")
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--compact", action="store_true", default=True)
    ap.add_argument("--dtype", choices=["f16", "f32"], default="f16")
    args = ap.parse_args()
    export_lora(args.lora, args.out, args.version, args.alpha, args.compact, args.dtype)


if __name__ == "__main__":
    main()
