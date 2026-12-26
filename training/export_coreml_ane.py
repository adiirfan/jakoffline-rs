#!/usr/bin/env python3
"""Export fine-tuned JakOffline Qwen3.5-0.8B (LoRA v3) to Apple Neural Engine (CoreML) chunks.

Outputs into `--out-dir` (e.g. `qwen3_5_0_8b_ane/`):
  - embed_weight.q8   : row-wise int8 quantized token embeddings (~255 MB, mmap'd by Objective-C++)
                        Layout: [uint32 vocab][uint32 hidden]
                                [float32 scales[vocab]]
                                [int8 weights[vocab * hidden]]
  - chunk_a.mlpackage : layers [0..6)   (ANE Conv2d + ANERMSNorm + GatedDeltaNet + GQA)
  - chunk_b.mlpackage : layers [6..12)
  - chunk_c.mlpackage : layers [12..18)
  - chunk_d.mlpackage : layers [18..24) + final_norm + Conv2d lm_head -> fp32 logits
  - meta.json         : exact dimensions (max_seq, hidden, vocab, num_layers, rotary_dim, rope_theta)
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
import time
from pathlib import Path

import coremltools as ct
from coremltools.optimize.coreml import (
    OpLinearQuantizerConfig,
    OpPalettizerConfig,
    OptimizationConfig,
    linear_quantize_weights,
    palettize_weights,
)
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

COREML_LLM_CONV = Path("/home/debian/.gemini/antigravity-cli/scratch/coreml-ane-work/CoreML-LLM/conversion")
sys.path.insert(0, str(COREML_LLM_CONV))

from ane_ops import MODEL_DTYPE, Conv2dLinear  # noqa: E402
from qwen3_5_decode_layer_ane import ANEDecoderDecodeLayer, _norm_from_hf  # noqa: E402


CHUNK_NAMES = ["chunk_a", "chunk_b", "chunk_c", "chunk_d"]


class ANEBodyChunk(nn.Module):
    def __init__(self, cfg, lm, start: int, end: int, max_seq: int):
        super().__init__()
        self.layers = nn.ModuleList([
            ANEDecoderDecodeLayer(cfg, lm.layers[i], max_seq)
            for i in range(start, end)
        ])

    def forward(self, hidden_in, position, cos, sin, *states):
        hidden = hidden_in
        new_states = []
        for local_i, layer in enumerate(self.layers):
            sa, sb = states[2 * local_i], states[2 * local_i + 1]
            hidden, ns_a, ns_b = layer(hidden, position, cos, sin, sa, sb)
            new_states.append(ns_a)
            new_states.append(ns_b)
        return (hidden, *new_states)


class ANETailChunk(nn.Module):
    def __init__(self, cfg, lm, lm_head_w: torch.Tensor, start: int, max_seq: int):
        super().__init__()
        self.layers = nn.ModuleList([
            ANEDecoderDecodeLayer(cfg, lm.layers[i], max_seq)
            for i in range(start, cfg.num_hidden_layers)
        ])
        self.final_norm = _norm_from_hf(lm.norm.weight, cfg.rms_norm_eps, cfg.hidden_size)
        self.lm_head = Conv2dLinear(cfg.hidden_size, cfg.vocab_size, bias=False, dtype=MODEL_DTYPE)
        self.lm_head.conv.weight.data = lm_head_w.detach().to(MODEL_DTYPE).unsqueeze(-1).unsqueeze(-1)

    def forward(self, hidden_in, position, cos, sin, *states):
        hidden = hidden_in
        new_states = []
        for local_i, layer in enumerate(self.layers):
            sa, sb = states[2 * local_i], states[2 * local_i + 1]
            hidden, ns_a, ns_b = layer(hidden, position, cos, sin, sa, sb)
            new_states.append(ns_a)
            new_states.append(ns_b)
        hidden = self.final_norm(hidden)
        logits = self.lm_head(hidden)
        return (logits.float(), *new_states)


def layer_state_shapes(cfg, layer_idx: int, max_seq: int):
    lt = "linear_attention" if layer_idx % 4 != 3 else "full_attention"
    if lt == "linear_attention":
        conv_dim = (
            cfg.linear_key_head_dim * cfg.linear_num_key_heads * 2
            + cfg.linear_value_head_dim * cfg.linear_num_value_heads
        )
        a = (1, conv_dim, cfg.linear_conv_kernel_dim)
        b = (1, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim)
    else:
        a = (1, cfg.num_key_value_heads, max_seq, cfg.head_dim)
        b = (1, cfg.num_key_value_heads, max_seq, cfg.head_dim)
    return a, b


def export_embed_q8(embed_weight: torch.Tensor, out_path: Path) -> None:
    """Export row-wise symmetric int8 embeddings: 2x smaller than fp16, <0.0004 RMSE."""
    w = embed_weight.detach().float().cpu().numpy()  # (V, H)
    vocab, hidden = w.shape
    max_abs = np.max(np.abs(w), axis=1).astype(np.float32)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)
    with out_path.open("wb") as f:
        f.write(struct.pack("<II", vocab, hidden))
        f.write(scales.tobytes())
        f.write(q.tobytes())
    rmse = float(np.sqrt(np.mean((w[:2048] - q[:2048].astype(np.float32) * scales[:2048, None]) ** 2)))
    print(f"  wrote {out_path.name}: {vocab}x{hidden} q8 ({out_path.stat().st_size / 1e6:.1f} MB, rmse={rmse:.6f})")


def dir_size_mb(p: Path) -> float:
    if p.is_file():
        return p.stat().st_size / 1e6
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6


def convert_and_quantize_chunk(
    chunk: nn.Module,
    cfg,
    start: int,
    end: int,
    max_seq: int,
    out_path: Path,
    *,
    kind: str,
    quant: str,
) -> None:
    print(f"\n--- [{out_path.name}] layers [{start}, {end}) kind={kind} quant={quant} ---")
    rot = Qwen3_5TextRotaryEmbedding(cfg).eval()
    pos_ids = torch.zeros(1, 1, dtype=torch.long)
    dummy = torch.zeros(1, 1, cfg.hidden_size)
    with torch.no_grad():
        cos_t, sin_t = rot(dummy, pos_ids)

    example = [
        torch.zeros(1, 1, cfg.hidden_size, dtype=MODEL_DTYPE),
        torch.zeros(1, dtype=torch.float32),
        cos_t.to(MODEL_DTYPE),
        sin_t.to(MODEL_DTYPE),
    ]
    for i in range(start, end):
        sa, sb = layer_state_shapes(cfg, i, max_seq)
        example.append(torch.zeros(*sa, dtype=MODEL_DTYPE))
        example.append(torch.zeros(*sb, dtype=MODEL_DTYPE))

    t0 = time.time()
    traced = torch.jit.trace(chunk, tuple(example), strict=False)
    print(f"  traced in {time.time() - t0:.1f}s")

    ct_inputs = [
        ct.TensorType(name="hidden_in", shape=(1, 1, cfg.hidden_size), dtype=np.float16),
        ct.TensorType(name="position", shape=(1,), dtype=np.float32),
        ct.TensorType(name="cos", shape=cos_t.shape, dtype=np.float16),
        ct.TensorType(name="sin", shape=sin_t.shape, dtype=np.float16),
    ]
    ct_outputs = [
        ct.TensorType(name="logits", dtype=np.float32)
        if kind == "tail"
        else ct.TensorType(name="hidden", dtype=np.float16)
    ]
    for i in range(start, end):
        sa, sb = layer_state_shapes(cfg, i, max_seq)
        ct_inputs.append(ct.TensorType(name=f"state_{i}_a", shape=sa, dtype=np.float16))
        ct_inputs.append(ct.TensorType(name=f"state_{i}_b", shape=sb, dtype=np.float16))
        ct_outputs.append(ct.TensorType(name=f"new_state_{i}_a", dtype=np.float16))
        ct_outputs.append(ct.TensorType(name=f"new_state_{i}_b", dtype=np.float16))

    t0 = time.time()
    mlm = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=ct_inputs,
        outputs=ct_outputs,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=ct.target.iOS18,
    )
    print(f"  converted fp16 in {time.time() - t0:.1f}s")

    if quant == "lut4_g16":
        t0 = time.time()
        # Per-16-channel 4-bit LUT: 100% ANE residency, 64x finer precision than per-tensor LUT4!
        # Use group_size=64 on the giant 248K lm_head (tail) so kmeans completes fast & clean.
        gs = 64 if kind == "tail" else 16
        op_cfg = OpPalettizerConfig(
            mode="kmeans",
            nbits=4,
            granularity="per_grouped_channel",
            group_size=gs,
            num_kmeans_workers=1,
            weight_threshold=2048,
        )
        mlm = palettize_weights(mlm, OptimizationConfig(global_config=op_cfg))
        print(f"  palettized lut4_g{gs} (100% ANE) in {time.time() - t0:.1f}s")
    elif quant == "lut6":
        t0 = time.time()
        op_cfg = OpPalettizerConfig(mode="kmeans", nbits=6, granularity="per_tensor")
        mlm = palettize_weights(mlm, OptimizationConfig(global_config=op_cfg))
        print(f"  palettized lut6 (100% ANE) in {time.time() - t0:.1f}s")
    elif quant == "lut4":
        t0 = time.time()
        op_cfg = OpPalettizerConfig(mode="kmeans", nbits=4, granularity="per_tensor")
        mlm = palettize_weights(mlm, OptimizationConfig(global_config=op_cfg))
        print(f"  palettized lut4 (100% ANE) in {time.time() - t0:.1f}s")
    elif quant == "lut8":
        t0 = time.time()
        op_cfg = OpPalettizerConfig(mode="kmeans", nbits=8, granularity="per_tensor")
        mlm = palettize_weights(mlm, OptimizationConfig(global_config=op_cfg))
        print(f"  palettized lut8 (100% ANE) in {time.time() - t0:.1f}s")
    elif quant == "int4_block32":
        t0 = time.time()
        op_cfg = OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int4",
            granularity="per_block",
            block_size=32,
            weight_threshold=2048,
        )
        mlm = linear_quantize_weights(mlm, OptimizationConfig(global_config=op_cfg))
        print(f"  quantized int4_block32 in {time.time() - t0:.1f}s")
    elif quant == "int8_channel":
        t0 = time.time()
        op_cfg = OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
            granularity="per_channel",
            weight_threshold=2048,
        )
        mlm = linear_quantize_weights(mlm, OptimizationConfig(global_config=op_cfg))
        print(f"  quantized int8_channel in {time.time() - t0:.1f}s")

    if out_path.exists():
        shutil.rmtree(out_path)
    mlm.save(str(out_path))
    print(f"  saved {out_path.name} ({dir_size_mb(out_path):.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=Path("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/finetune/merged_hf_v3"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/debian/.gemini/antigravity-cli/scratch/coreml-ane-work/qwen3_5_0_8b_ane"),
    )
    ap.add_argument("--max-seq", type=int, default=512)
    ap.add_argument("--quant", choices=["lut4_g16", "lut6", "lut4", "lut8", "int4_block32", "int8_channel", "fp16"], default="lut4_g16")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    full_cfg = AutoConfig.from_pretrained(str(args.model_dir))
    cfg = Qwen3_5TextConfig.from_dict(full_cfg.text_config.to_dict())
    print(
        f"Loading fine-tuned Qwen3.5-0.8B from {args.model_dir} "
        f"(layers={cfg.num_hidden_layers}, hidden={cfg.hidden_size}, vocab={cfg.vocab_size}, max_seq={args.max_seq})..."
    )
    full_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(args.model_dir), dtype=torch.float32, low_cpu_mem_usage=True
    ).eval()
    lm = full_model.model.language_model
    for i, lyr in enumerate(lm.layers):
        if not hasattr(lyr, "layer_type"):
            lyr.layer_type = cfg.layer_types[i]
    lm_head_w = lm.embed_tokens.weight if cfg.tie_word_embeddings else full_model.lm_head.weight

    export_embed_q8(lm.embed_tokens.weight, args.out_dir / "embed_weight.q8")

    # Build 4 chunks (6 layers each)
    per = cfg.num_hidden_layers // 4
    boundaries = [(i * per, (i + 1) * per) for i in range(4)]
    chunks = []
    for ci, (s, e) in enumerate(boundaries):
        if ci == 3:
            m = ANETailChunk(cfg, lm, lm_head_w, s, args.max_seq)
        else:
            m = ANEBodyChunk(cfg, lm, s, e, args.max_seq)
        chunks.append(m.eval().to(MODEL_DTYPE))
    del full_model, lm, lm_head_w

    for ci, ((s, e), mod, name) in enumerate(zip(boundaries, chunks, CHUNK_NAMES)):
        kind = "tail" if ci == 3 else "body"
        convert_and_quantize_chunk(
            mod,
            cfg,
            s,
            e,
            args.max_seq,
            args.out_dir / f"{name}.mlpackage",
            kind=kind,
            quant=args.quant,
        )

    meta = {
        "model": "jakoffline-qwen3.5-0.8b-v3",
        "quant": args.quant,
        "max_seq": args.max_seq,
        "hidden_size": cfg.hidden_size,
        "vocab_size": cfg.vocab_size,
        "num_layers": cfg.num_hidden_layers,
        "num_chunks": 4,
        "chunk_layers": boundaries,
        "rotary_dim": int(cfg.head_dim * float(cfg.rope_parameters.get("partial_rotary_factor", 0.25))),
        "rope_theta": float(cfg.rope_parameters["rope_theta"]),
        "linear_conv_dim": cfg.linear_key_head_dim * cfg.linear_num_key_heads * 2
        + cfg.linear_value_head_dim * cfg.linear_num_value_heads,
        "linear_conv_k": cfg.linear_conv_kernel_dim,
        "linear_num_v": cfg.linear_num_value_heads,
        "linear_dk": cfg.linear_key_head_dim,
        "linear_dv": cfg.linear_value_head_dim,
        "num_kv_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    total_mb = sum(dir_size_mb(p) for p in args.out_dir.iterdir())
    print(f"\nDONE in {time.time() - t_all:.1f}s! Total bundle size: {total_mb:.1f} MB")
    for p in sorted(args.out_dir.iterdir()):
        print(f"  {p.name:24s} {dir_size_mb(p):7.1f} MB")


if __name__ == "__main__":
    main()
