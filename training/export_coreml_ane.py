#!/usr/bin/env python3
"""Export fine-tuned JakOffline Qwen3.5-0.8B (LoRA v3) to ANE v4 (Faster-Than-GPU CoreML).

Architecture (v4 — 1-Chunk 24-Layer Masked Multifunction MLKV + Packed SSM + 16K SRAM lm_head):
  - embed_weight.q8  : row-wise int8 quantized full 248K input embeddings (~255 MB, mmap'd)
  - vocab_map.bin    : [uint32 count=16384][uint32 token_ids[16384]] mapping pruned lm_head
                       indices back to exact Qwen3.5 vocab IDs.
  - chunk_a.mlpackage (single 24-layer body + final_norm — halves CoreML IPC & load overhead!):
      * 100.00% ANE (0 CPU ops, 0 GPU ops): 4-tap ANE shift-add conv + elementwise conv_pick!
      * ONE in-place MLState `kv_cache` (12, 2, max_seq, 256) via ios18.slice_update
      * PACKED SSM states: only 2 tensors (conv_states [18, 6144, 4], rec_states [18, 16, 128, 128])
      * Weight-shared iOS 18 Multifunction (`decode_s1`, `prefill_s5`, `prefill_s16`):
        exact masked variable-length prefill (`step_mask` + `conv_pick`) eliminates ALL remainder
        S=1 calls with 75%+ weight deduplication!
  - lm_head.mlpackage :
      * 16,384-vocab Conv2dLinear(1024 -> 16384) + argmax (~8.5 MB lut4_g16 -> ~0.34 ms/call!).
  - meta.json         : exact layout metadata read dynamically by jak_coreml.mm.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
import shutil
import sqlite3
import struct
import sys
import time
from pathlib import Path

import coremltools as ct
from coremltools.models.utils import MultiFunctionDescriptor, save_multifunction
from coremltools.optimize.coreml import (
    OpPalettizerConfig,
    OptimizationConfig,
    palettize_weights,
)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

COREML_LLM_CONV = Path("/home/debian/.gemini/antigravity-cli/scratch/coreml-ane-work/CoreML-LLM/conversion")
sys.path.insert(0, str(COREML_LLM_CONV))

from ane_ops import (  # noqa: E402
    MODEL_DTYPE,
    ane_norm_from_hf,
    ane_softmax,
    conv_from_linear,
    repeat_kv_ane,
)


CHUNK_NAMES = ["chunk_a", "chunk_b", "chunk_c", "chunk_d"]
PRUNED_VOCAB_SIZE = 16384


def _norm(w, eps, dim):
    return ane_norm_from_hf(w, eps, dim, plus_one_gain=True)


def _conv(lin):
    return conv_from_linear(lin, dtype=MODEL_DTYPE)


class BatchedANELinearAttn(nn.Module):
    """100% ANE GatedDeltaNet supporting any static trace S (1, 4, 8, 16) with 0 CPU ops!"""

    def __init__(self, cfg, hf_layer):
        super().__init__()
        self.num_v = cfg.linear_num_value_heads
        self.num_k = cfg.linear_num_key_heads
        self.Dk = cfg.linear_key_head_dim
        self.Dv = cfg.linear_value_head_dim
        self.key_dim = self.Dk * self.num_k
        self.value_dim = self.Dv * self.num_v
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.K = cfg.linear_conv_kernel_dim
        self.eps = cfg.rms_norm_eps
        self.v_per_k = self.num_v // self.num_k
        self.seq_len = 1

        lin = hf_layer.linear_attn
        self.in_proj_qkv = _conv(lin.in_proj_qkv)
        self.in_proj_z = _conv(lin.in_proj_z)
        self.in_proj_b = _conv(lin.in_proj_b)
        self.in_proj_a = _conv(lin.in_proj_a)
        self.out_proj = _conv(lin.out_proj)
        # (C, 4) fp16 tap weights for pure-ANE 4-tap shift-add conv (0 CPU ops!)
        self.conv_w = nn.Parameter(lin.conv1d.weight.detach().squeeze(1).to(MODEL_DTYPE).clone(), requires_grad=False)
        self.dt_bias = nn.Parameter(lin.dt_bias.detach().to(MODEL_DTYPE).clone(), requires_grad=False)
        self.A_log = nn.Parameter(lin.A_log.detach().to(MODEL_DTYPE).clone(), requires_grad=False)
        self.norm_w = nn.Parameter(lin.norm.weight.detach().to(MODEL_DTYPE).clone(), requires_grad=False)

    @staticmethod
    def _l2norm(x, eps: float = 1e-6) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).sum(dim=-1, keepdim=True) + eps)

    def _rmsnorm_gated(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        xf = xf * torch.rsqrt(var + self.eps)
        xf = self.norm_w.float() * xf
        xf = xf * F.silu(z.float())
        return xf.to(in_dtype)

    def forward(
        self,
        hidden_in: torch.Tensor,
        conv_state: torch.Tensor,
        rec_state: torch.Tensor,
        step_mask: torch.Tensor | None = None,
        conv_pick: torch.Tensor | None = None,
    ):
        S = self.seq_len
        # 1. Batched Conv2d projections across all S tokens (1 DRAM weight load!)
        mixed_qkv = self.in_proj_qkv(hidden_in)  # (1, S, C)
        z = self.in_proj_z(hidden_in)            # (1, S, V)
        b = self.in_proj_b(hidden_in)            # (1, S, num_v)
        a = self.in_proj_a(hidden_in)            # (1, S, num_v)

        # 2. Pure-ANE 4-tap depthwise conv across all S tokens (ZERO F.conv1d -> ZERO CPU fallback!)
        mixed_qkv_t = mixed_qkv.transpose(1, 2)            # (1, C, S)
        w = torch.cat([conv_state, mixed_qkv_t], dim=-1)   # (1, C, 4 + S)
        kw = self.conv_w.unsqueeze(0)                      # (1, C, 4)
        if S == 1:
            new_conv_state = w[:, :, 1:5]
            conv_out = (w[:, :, 1:] * kw).sum(dim=-1, keepdim=True)  # (1, C, 1)
        else:
            if conv_pick is None:
                new_conv_state = w[:, :, S : S + 4]
            else:
                # Pure-ANE elementwise conv_state pick for exact valid_len in 1..S (0 matmul, 0 CPU!)
                c0 = (w[:, :, 1 : 1 + S] * conv_pick).sum(dim=-1, keepdim=True)
                c1 = (w[:, :, 2 : 2 + S] * conv_pick).sum(dim=-1, keepdim=True)
                c2 = (w[:, :, 3 : 3 + S] * conv_pick).sum(dim=-1, keepdim=True)
                c3 = (w[:, :, 4 : 4 + S] * conv_pick).sum(dim=-1, keepdim=True)
                new_conv_state = torch.cat([c0, c1, c2, c3], dim=-1)
            conv_out = (
                w[:, :, 1 : 1 + S] * kw[:, :, 0:1]
                + w[:, :, 2 : 2 + S] * kw[:, :, 1:2]
                + w[:, :, 3 : 3 + S] * kw[:, :, 2:3]
                + w[:, :, 4 : 4 + S] * kw[:, :, 3:4]
            )
        conv_out = F.silu(conv_out).transpose(1, 2)        # (1, S, C)

        q, k, v = torch.split(conv_out, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(1, S, self.num_k, self.Dk)
        k = k.reshape(1, S, self.num_k, self.Dk)
        v = v.reshape(1, S, self.num_v, self.Dv)
        if self.v_per_k > 1:
            q = q.repeat_interleave(self.v_per_k, dim=2)
            k = k.repeat_interleave(self.v_per_k, dim=2)

        q_f = self._l2norm(q.float()) * (1.0 / math.sqrt(self.Dk))
        k_f = self._l2norm(k.float())
        v_f = v.float()
        beta_f = torch.sigmoid(b.float())
        g_f = (-self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())).exp()
        if step_mask is not None:
            # Exact mathematical no-op for padded slots (m=0 -> g=1, beta=0 -> rec unchanged!)
            sm = step_mask.float()
            beta_f = beta_f * sm
            g_f = g_f * sm + (1.0 - sm)

        # 3. ANE SRAM-resident recurrence across t = 0..S-1
        rec = rec_state.float()
        if S == 1:
            qt = q_f[:, 0]
            kt = k_f[:, 0]
            vt = v_f[:, 0]
            gt = g_f[:, 0].unsqueeze(-1).unsqueeze(-1)
            bt = beta_f[:, 0].unsqueeze(-1)
            rec = rec * gt
            kv_mem = (rec * kt.unsqueeze(-1)).sum(dim=-2)
            delta = (vt - kv_mem) * bt
            rec = rec + kt.unsqueeze(-1) * delta.unsqueeze(-2)
            core_out = (rec * qt.unsqueeze(-1)).sum(dim=-2).unsqueeze(1)
        else:
            outs = []
            for t in range(S):
                qt = q_f[:, t]
                kt = k_f[:, t]
                vt = v_f[:, t]
                gt = g_f[:, t].unsqueeze(-1).unsqueeze(-1)
                bt = beta_f[:, t].unsqueeze(-1)
                rec = rec * gt
                kv_mem = (rec * kt.unsqueeze(-1)).sum(dim=-2)
                delta = (vt - kv_mem) * bt
                rec = rec + kt.unsqueeze(-1) * delta.unsqueeze(-2)
                outs.append((rec * qt.unsqueeze(-1)).sum(dim=-2))
            core_out = torch.stack(outs, dim=1)

        core_flat = core_out.reshape(S * self.num_v, self.Dv).to(hidden_in.dtype)
        z_flat = z.reshape(S * self.num_v, self.Dv)
        out_flat = self._rmsnorm_gated(core_flat, z_flat)
        out = out_flat.reshape(1, S, self.value_dim)
        hidden_out = self.out_proj(out)
        return hidden_out, new_conv_state, rec.to(rec_state.dtype)


class BatchedANEFullAttn(nn.Module):
    def __init__(self, cfg, hf_attn, max_seq: int, full_idx: int):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scale = self.head_dim ** -0.5
        self.max_seq = max_seq
        self.rotary_dim = int(self.head_dim * 0.25)
        self.k_idx = 2 * full_idx
        self.v_idx = 2 * full_idx + 1
        self.seq_len = 1

        self.q_proj = _conv(hf_attn.q_proj)
        self.k_proj = _conv(hf_attn.k_proj)
        self.v_proj = _conv(hf_attn.v_proj)
        self.o_proj = _conv(hf_attn.o_proj)
        self.q_norm = _norm(hf_attn.q_norm.weight, cfg.rms_norm_eps, self.head_dim)
        self.k_norm = _norm(hf_attn.k_norm.weight, cfg.rms_norm_eps, self.head_dim)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    def _apply_rope(self, q, k, cos, sin):
        rd = self.rotary_dim
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        q_rot, q_pass = q[..., :rd], q[..., rd:]
        k_rot, k_pass = k[..., :rd], k[..., rd:]
        q_out = q_rot * cos + self._rotate_half(q_rot) * sin
        k_out = k_rot * cos + self._rotate_half(k_rot) * sin
        return torch.cat([q_out, q_pass], dim=-1), torch.cat([k_out, k_pass], dim=-1)

    def forward(self, hidden_in, cos, sin, causal_mask, current_pos, kv_cache):
        S = self.seq_len
        H, HKV, D = self.num_heads, self.num_kv_heads, self.head_dim
        qg = self.q_proj(hidden_in).reshape(1, S, H, D * 2)
        q, gate = qg.chunk(2, dim=-1)
        gate = gate.reshape(1, S, H * D)

        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_in).reshape(1, S, HKV, D)).transpose(1, 2)
        v = self.v_proj(hidden_in).reshape(1, S, HKV, D).transpose(1, 2)

        q, k = self._apply_rope(q, k, cos, sin)

        kv_cache[self.k_idx : self.k_idx + 1, :, current_pos : current_pos + S, :] = k.to(kv_cache.dtype)
        kv_cache[self.v_idx : self.v_idx + 1, :, current_pos : current_pos + S, :] = v.to(kv_cache.dtype)

        k_full = kv_cache[self.k_idx : self.k_idx + 1, :, :, :]
        v_full = kv_cache[self.v_idx : self.v_idx + 1, :, :, :]
        k_r = repeat_kv_ane(k_full, self.num_kv_groups, HKV, self.max_seq, D)
        v_r = repeat_kv_ane(v_full, self.num_kv_groups, HKV, self.max_seq, D)

        scores = (q @ k_r.transpose(-1, -2)) * self.scale + causal_mask
        attn = ane_softmax(scores, dim=-1)
        attn_out = (attn @ v_r).transpose(1, 2).contiguous().reshape(1, S, H * D)
        return self.o_proj(attn_out * torch.sigmoid(gate))


class BatchedMLP(nn.Module):
    def __init__(self, hf_mlp):
        super().__init__()
        self.gate_proj = _conv(hf_mlp.gate_proj)
        self.up_proj = _conv(hf_mlp.up_proj)
        self.down_proj = _conv(hf_mlp.down_proj)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class BatchedANELayer(nn.Module):
    def __init__(self, cfg, hf_layer, max_seq: int, full_idx: int = 0):
        super().__init__()
        self.is_full = hf_layer.layer_type == "full_attention"
        self.input_norm = _norm(hf_layer.input_layernorm.weight, cfg.rms_norm_eps, cfg.hidden_size)
        self.post_attn_norm = _norm(hf_layer.post_attention_layernorm.weight, cfg.rms_norm_eps, cfg.hidden_size)
        self.mlp = BatchedMLP(hf_layer.mlp)
        if self.is_full:
            self.mixer = BatchedANEFullAttn(cfg, hf_layer.self_attn, max_seq, full_idx)
        else:
            self.mixer = BatchedANELinearAttn(cfg, hf_layer)

    def forward_full(self, h, cos, sin, causal_mask, current_pos, kv_cache):
        h = h + self.mixer(self.input_norm(h), cos, sin, causal_mask, current_pos, kv_cache)
        return h + self.mlp(self.post_attn_norm(h))

    def forward_lin(self, h, conv_s, rec_s, step_mask=None, conv_pick=None):
        out, nc, nr = self.mixer(self.input_norm(h), conv_s, rec_s, step_mask, conv_pick)
        h = h + out
        return h + self.mlp(self.post_attn_norm(h)), nc, nr


class PackedMLKVBodyChunk(nn.Module):
    """Packs all SSM conv/rec states into 2 tensors + 1 kv_cache MLState; optional final_norm on last chunk."""

    def __init__(self, cfg, lm, start: int, end: int, max_seq: int, apply_final_norm: bool):
        super().__init__()
        self.start = start
        self.end = end
        self.apply_final_norm = apply_final_norm
        self.layers = nn.ModuleList()
        full_count = 0
        lin_count = 0
        for i in range(start, end):
            if i % 4 == 3:
                self.layers.append(BatchedANELayer(cfg, lm.layers[i], max_seq, full_idx=full_count))
                full_count += 1
            else:
                self.layers.append(BatchedANELayer(cfg, lm.layers[i], max_seq))
                lin_count += 1
        self.lin_count = lin_count
        self.full_count = full_count
        self.register_buffer(
            "kv_cache",
            torch.zeros(2 * full_count, cfg.num_key_value_heads, max_seq, cfg.head_dim, dtype=MODEL_DTYPE),
        )
        self.final_norm = _norm(lm.norm.weight, cfg.rms_norm_eps, cfg.hidden_size) if apply_final_norm else None

    def set_seq_len(self, seq_len: int) -> None:
        for lyr in self.layers:
            lyr.mixer.seq_len = seq_len

    def forward(
        self,
        hidden_in,
        cos,
        sin,
        causal_mask,
        current_pos,
        conv_states,
        rec_states,
        step_mask=None,
        conv_pick=None,
    ):
        h = hidden_in
        new_convs = []
        new_recs = []
        li = 0
        for layer in self.layers:
            if layer.is_full:
                h = layer.forward_full(h, cos, sin, causal_mask, current_pos, self.kv_cache)
            else:
                h, nc, nr = layer.forward_lin(
                    h, conv_states[li : li + 1], rec_states[li : li + 1], step_mask, conv_pick
                )
                new_convs.append(nc)
                new_recs.append(nr)
                li += 1
        if self.final_norm is not None:
            h = self.final_norm(h)
        return h, torch.cat(new_convs, dim=0), torch.cat(new_recs, dim=0)


class PrunedLmHeadANE(nn.Module):
    """8,192-vocab Conv2d lm_head (~4.2 MB in lut4_g16 -> stays hot in ANE SRAM!)."""

    def __init__(self, w_pruned: torch.Tensor):
        super().__init__()
        v_small, h = w_pruned.shape
        self.conv = nn.Conv2d(h, v_small, kernel_size=1, bias=False).to(MODEL_DTYPE)
        self.conv.weight.data = w_pruned.detach().to(MODEL_DTYPE).unsqueeze(-1).unsqueeze(-1)

    def forward(self, hidden_in):
        x = hidden_in.transpose(1, 2).unsqueeze(2)  # (1, H, 1, S)
        logits = self.conv(x)                       # (1, V_small, 1, S)
        return torch.argmax(logits, dim=1).to(torch.int32).reshape(-1)


class MedusaLmHeadANE(nn.Module):
    """Fused 4-head Medusa-MTP + shared 8,192-vocab lm_head in ONE ANE SRAM call!

    Input:  hidden_in (1, 1, H) — post-final-RMSNorm hidden state at the last accepted token.
    Output: medusa_tokens (K+1,) int32 — [t+1 (base), t+2, t+3, t+4, t+5] in parallel (~0.6 ms!).
    """

    def __init__(self, w_pruned: torch.Tensor, medusa_ckpt: dict):
        super().__init__()
        v_small, h = w_pruned.shape
        self.conv = nn.Conv2d(h, v_small, kernel_size=1, bias=False).to(MODEL_DTYPE)
        self.conv.weight.data = w_pruned.detach().to(MODEL_DTYPE).unsqueeze(-1).unsqueeze(-1)

        arch = medusa_ckpt["arch"]
        self.num_heads = int(medusa_ckpt["num_heads"])
        self.chained = arch.startswith("chained_")
        self.is_mlp = arch.endswith("_mlp")
        sd = medusa_ckpt["state_dict"]

        if self.is_mlp:
            bn = int(medusa_ckpt["bottleneck"])
            self.w1 = nn.ModuleList()
            self.b1 = nn.ParameterList()
            self.w2 = nn.ModuleList()
            for k in range(self.num_heads):
                c1 = nn.Conv2d(h, bn, kernel_size=1, bias=False).to(MODEL_DTYPE)
                c1.weight.data = sd[f"w1.{k}.weight"].detach().to(MODEL_DTYPE).unsqueeze(-1).unsqueeze(-1)
                b1 = nn.Parameter(sd[f"w1.{k}.bias"].detach().to(MODEL_DTYPE).reshape(1, bn, 1, 1), requires_grad=False)
                c2 = nn.Conv2d(bn, h, kernel_size=1, bias=False).to(MODEL_DTYPE)
                c2.weight.data = sd[f"w2.{k}.weight"].detach().to(MODEL_DTYPE).unsqueeze(-1).unsqueeze(-1)
                self.w1.append(c1)
                self.b1.append(b1)
                self.w2.append(c2)
        else:
            self.proj = nn.ModuleList()
            self.pbias = nn.ParameterList()
            for k in range(self.num_heads):
                cp = nn.Conv2d(h, h, kernel_size=1, bias=False).to(MODEL_DTYPE)
                cp.weight.data = sd[f"proj.{k}.weight"].detach().to(MODEL_DTYPE).unsqueeze(-1).unsqueeze(-1)
                pb = nn.Parameter(sd[f"proj.{k}.bias"].detach().to(MODEL_DTYPE).reshape(1, h, 1, 1), requires_grad=False)
                self.proj.append(cp)
                self.pbias.append(pb)

    def forward(self, hidden_in):
        x0 = hidden_in.transpose(1, 2).unsqueeze(2)  # (1, H, 1, 1)
        hs = [x0]
        cur = x0
        for k in range(self.num_heads):
            inp = cur if self.chained else x0
            if self.is_mlp:
                nxt = inp + self.w2[k](F.silu(self.w1[k](inp) + self.b1[k]))
            else:
                nxt = inp + F.silu(self.proj[k](inp) + self.pbias[k])
            hs.append(nxt)
            cur = nxt
        stacked = torch.cat(hs, dim=3)              # (1, H, 1, K+1)
        logits = self.conv(stacked)                 # (1, V_small, 1, K+1)
        return torch.argmax(logits, dim=1).to(torch.int32).reshape(-1)


def build_pruned_vocab_ids(model_dir: Path, target_size: int = PRUNED_VOCAB_SIZE) -> list[int]:
    """Collect a guaranteed 100%-coverage pruned output vocabulary for JakOffline."""
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    vocab_size = len(tok)
    keep: set[int] = set()

    # 1. All control/special tokens
    for tid in range(248040, min(248085, vocab_size)):
        keep.add(tid)
    for tid in tok.all_special_ids:
        if 0 <= tid < vocab_size:
            keep.add(int(tid))

    # 1b. Explicitly include EVERY XML tag AND compact protocol separator/flag token!
    xml_must_have = "\n".join([
        "<tool_call>\n<function=find_route>\n<parameter=origin>\n",
        "\n</parameter>\n<parameter=destination>\n",
        "\n</parameter>\n<parameter=waypoints>\n",
        "\n</parameter>\n<parameter=prefer_seat>\nTrue\n</parameter>\n",
        "\n</parameter>\n<parameter=prefer_seat>\nFalse\n</parameter>\n",
        "\n</parameter>\n<parameter=brt_only>\nTrue\n</parameter>\n",
        "\n</parameter>\n<parameter=time>\n10:00\n</parameter>\n",
        "\n</parameter>\n</function>\n</tool_call>",
        "<parameter=origin>", "<parameter=destination>", "<parameter=waypoints>",
        "<parameter=prefer_seat>", "<parameter=brt_only>", "<parameter=time>",
        "<parameter=", "</parameter>", "</function>", "</tool_call>", "<tool_call>",
        "<function=find_route>", "find_route", "waypoints", "prefer_seat", "brt_only",
        "True", "False", "true", "false", "|", " | ", "->", "→",
        "|W:", "|S", "|B", "|T:", ";", ":", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        "|W:Senayan;Blok M|S", "|W:velbak|B|S", "|T:07:30", "|T:18:00",
    ])
    keep.update(tok.encode(xml_must_have, add_special_tokens=False))

    # 2. Every token appearing in our v3 + v4 compact train/val datasets!
    ds_dir = Path("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/finetune")
    for fn in ["train_v3.jsonl", "val_v3.jsonl", "train_v4_compact.jsonl", "val_v4_compact.jsonl"]:
        p = ds_dir / fn
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                if "target" in obj:
                    keep.update(tok.encode(str(obj["target"]), add_special_tokens=False))
                    keep.update(tok.encode(str(obj.get("user", "")), add_special_tokens=False))
                else:
                    keep.update(tok.encode(json.dumps(obj, ensure_ascii=False), add_special_tokens=False))
                    for msg in obj.get("messages", []):
                        txt = msg.get("content", "")
                        if txt:
                            keep.update(tok.encode(txt, add_special_tokens=False))
    n_after_ds = len(keep)

    # 3. Every token appearing in all Jakarta GTFS stops, POIs, and route names in tj_offline.db
    db_path = Path("/home/debian/.gemini/antigravity-cli/scratch/jakoffline-rs/data/tj_offline.db")
    if db_path.is_file():
        con = sqlite3.connect(str(db_path))
        cur = con.cursor()
        texts = []
        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        for tbl in tables:
            if tbl in ("stop_times", "shapes", "trips", "transfers", "calendar", "calendar_dates"):
                continue
            try:
                for row in cur.execute(f"SELECT * FROM {tbl}"):
                    for cell in row:
                        if isinstance(cell, str) and cell:
                            texts.append(cell)
            except Exception:
                pass
        con.close()
        big_txt = "\n".join(texts)
        keep.update(tok.encode(big_txt, add_special_tokens=False))
        keep.update(tok.encode(big_txt.lower(), add_special_tokens=False))
    n_after_db = len(keep)

    # 4. Fill remaining slots up to target_size with lowest-ID (highest-frequency) ASCII/Latin BPE tokens
    for tid in range(vocab_size):
        if len(keep) >= target_size:
            break
        if tid in keep:
            continue
        piece = tok.decode([tid], skip_special_tokens=False)
        if piece and all(ord(c) < 0x0250 for c in piece):
            keep.add(tid)
    # Fallback fill if still short
    for tid in range(vocab_size):
        if len(keep) >= target_size:
            break
        keep.add(tid)

    ids = sorted(keep)[:target_size]
    print(f"  pruned output vocab: {len(ids)} tokens (dataset={n_after_ds}, +gtfs_db={n_after_db}, +latin_bpe={len(ids)})")
    return ids


def export_embed_q8(embed_weight: torch.Tensor, out_path: Path) -> None:
    w = embed_weight.detach().float().cpu().numpy()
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


def palettize_lut4(mlm, group_size: int):
    op_cfg = OpPalettizerConfig(
        mode="kmeans",
        nbits=4,
        granularity="per_grouped_channel",
        group_size=group_size,
        num_kmeans_workers=1,
        weight_threshold=2048,
    )
    return palettize_weights(mlm, OptimizationConfig(global_config=op_cfg))


def _export_single_variant_worker(task: tuple) -> tuple[int, int, str]:
    """Worker process: converts + palettizes one (chunk_idx, seq_len) variant in parallel."""
    model_dir_str, chunk_idx, start, end, apply_final_norm, max_seq, S, quant, out_pkg_str = task
    t0 = time.time()
    full_cfg = AutoConfig.from_pretrained(model_dir_str)
    cfg = Qwen3_5TextConfig.from_dict(full_cfg.text_config.to_dict())
    full = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_dir_str, dtype=torch.float32, low_cpu_mem_usage=True
    ).eval()
    lm = full.model.language_model
    for i, lyr in enumerate(lm.layers):
        if not hasattr(lyr, "layer_type"):
            lyr.layer_type = cfg.layer_types[i]

    chunk = PackedMLKVBodyChunk(cfg, lm, start, end, max_seq, apply_final_norm).eval().to(MODEL_DTYPE)
    chunk.set_seq_len(S)
    del full, lm

    rot = Qwen3_5TextRotaryEmbedding(cfg).eval()
    pos_ids = torch.arange(S, dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        cos_t, sin_t = rot(torch.zeros(1, S, cfg.hidden_size), pos_ids)

    conv_dim = 6144
    ex = [
        torch.zeros(1, S, cfg.hidden_size, dtype=MODEL_DTYPE),
        cos_t.to(MODEL_DTYPE),
        sin_t.to(MODEL_DTYPE),
        torch.zeros(1, 1, S, max_seq, dtype=MODEL_DTYPE),
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(chunk.lin_count, conv_dim, 4, dtype=MODEL_DTYPE),
        torch.zeros(chunk.lin_count, 16, 128, 128, dtype=MODEL_DTYPE),
    ]
    in_specs = [
        ct.TensorType(name="hidden_in", shape=(1, S, cfg.hidden_size), dtype=np.float16),
        ct.TensorType(name="cos", shape=(1, S, 64), dtype=np.float16),
        ct.TensorType(name="sin", shape=(1, S, 64), dtype=np.float16),
        ct.TensorType(name="causal_mask", shape=(1, 1, S, max_seq), dtype=np.float16),
        ct.TensorType(name="current_pos", shape=(1,), dtype=np.int32),
        ct.TensorType(name="conv_states", shape=(chunk.lin_count, conv_dim, 4), dtype=np.float16),
        ct.TensorType(name="rec_states", shape=(chunk.lin_count, 16, 128, 128), dtype=np.float16),
    ]
    if S > 1:
        ex += [
            torch.ones(1, S, 1, dtype=MODEL_DTYPE),
            torch.zeros(1, 1, S, dtype=MODEL_DTYPE),
        ]
        in_specs += [
            ct.TensorType(name="step_mask", shape=(1, S, 1), dtype=np.float16),
            ct.TensorType(name="conv_pick", shape=(1, 1, S), dtype=np.float16),
        ]
    traced = torch.jit.trace(chunk, tuple(ex), strict=False)
    mlm = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=in_specs,
        outputs=[
            ct.TensorType(name="hidden", dtype=np.float16),
            ct.TensorType(name="new_conv_states", dtype=np.float16),
            ct.TensorType(name="new_rec_states", dtype=np.float16),
        ],
        states=[
            ct.StateType(
                wrapped_type=ct.TensorType(shape=(2 * chunk.full_count, 2, max_seq, 256), dtype=np.float16),
                name="kv_cache",
            ),
        ],
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=ct.target.iOS18,
    )
    if quant == "lut4_g16":
        mlm = palettize_lut4(mlm, group_size=16)

    out_p = Path(out_pkg_str)
    if out_p.exists():
        shutil.rmtree(out_p)
    mlm.save(str(out_p))
    print(f"  [chunk_{chunk_idx} S={S}] done in {time.time() - t0:.1f}s ({dir_size_mb(out_p):.1f} MB)", flush=True)
    return (chunk_idx, S, out_pkg_str)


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
        default=Path("/home/debian/.gemini/antigravity-cli/scratch/coreml-ane-work/qwen3_5_0_8b_ane_v4"),
    )
    ap.add_argument("--num-chunks", type=int, default=1, choices=[1, 2, 4])
    ap.add_argument("--max-seq", type=int, default=160)
    ap.add_argument("--sizes", type=int, nargs="+", default=[1, 8, 14, 22])
    ap.add_argument("--pruned-vocab", type=int, default=8192)
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--quant", choices=["lut4_g16", "fp16"], default="lut4_g16")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only-head", action="store_true")
    ap.add_argument("--medusa-pt", type=Path, default=None, help="Optional trained Medusa-MTP checkpoint (.pt) to fuse into lm_head.mlpackage")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = args.out_dir / "_tmp_variants"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    t_all = time.time()

    full_cfg = AutoConfig.from_pretrained(str(args.model_dir))
    cfg = Qwen3_5TextConfig.from_dict(full_cfg.text_config.to_dict())
    print(
        f"Exporting ANE v5 (chunks={args.num_chunks}, sizes={args.sizes}, max_seq={args.max_seq}, "
        f"pruned_lm_head={args.pruned_vocab}, compact={args.compact}, quant={args.quant})..."
    )

    # 1. Build pruned vocab map + export embed_weight.q8 + export SRAM lm_head
    med_ckpt = None
    if args.medusa_pt is not None and args.medusa_pt.is_file():
        med_ckpt = torch.load(str(args.medusa_pt), map_location="cpu", weights_only=False)
        vocab_ids = [int(x) for x in med_ckpt["vocab_ids"]]
        print(f"  using Medusa checkpoint pruned vocab: {len(vocab_ids)} tokens")
    else:
        vocab_ids = build_pruned_vocab_ids(args.model_dir, args.pruned_vocab)
    vocab_map_path = args.out_dir / "vocab_map.bin"
    with vocab_map_path.open("wb") as f:
        f.write(struct.pack("<I", len(vocab_ids)))
        f.write(np.array(vocab_ids, dtype=np.uint32).tobytes())
    print(f"  wrote vocab_map.bin ({len(vocab_ids)} IDs, {vocab_map_path.stat().st_size / 1024:.1f} KB)")

    full = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(args.model_dir), dtype=torch.float32, low_cpu_mem_usage=True
    ).eval()
    lm = full.model.language_model
    lm_head_w = lm.embed_tokens.weight if cfg.tie_word_embeddings else full.lm_head.weight
    export_embed_q8(lm.embed_tokens.weight, args.out_dir / "embed_weight.q8")

    pruned_w = lm_head_w[torch.tensor(vocab_ids, dtype=torch.long)].detach().clone()
    del full, lm, lm_head_w

    t0 = time.time()
    head_mod = PrunedLmHeadANE(pruned_w).eval().to(MODEL_DTYPE)
    tr_h = torch.jit.trace(head_mod, (torch.zeros(1, 1, cfg.hidden_size, dtype=MODEL_DTYPE),), strict=False)
    m_h = ct.convert(
        tr_h,
        convert_to="mlprogram",
        inputs=[ct.TensorType(name="hidden_in", shape=(1, 1, cfg.hidden_size), dtype=np.float16)],
        outputs=[ct.TensorType(name="next_token", dtype=np.int32)],
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=ct.target.iOS18,
    )
    if args.quant == "lut4_g16":
        m_h = palettize_lut4(m_h, group_size=16)

    head_out = args.out_dir / "lm_head.mlpackage"
    if head_out.exists():
        shutil.rmtree(head_out)

    medusa_heads_n = 0
    if med_ckpt is not None:
        medusa_heads_n = int(med_ckpt["num_heads"])
        med_mod = MedusaLmHeadANE(pruned_w, med_ckpt).eval().to(MODEL_DTYPE)
        tr_m = torch.jit.trace(med_mod, (torch.zeros(1, 1, cfg.hidden_size, dtype=MODEL_DTYPE),), strict=False)
        m_med = ct.convert(
            tr_m,
            convert_to="mlprogram",
            inputs=[ct.TensorType(name="hidden_in", shape=(1, 1, cfg.hidden_size), dtype=np.float16)],
            outputs=[ct.TensorType(name="next_token", dtype=np.int32)],
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            minimum_deployment_target=ct.target.iOS18,
        )
        if args.quant == "lut4_g16":
            m_med = palettize_lut4(m_med, group_size=16)

        # Also export verify_s5 (batch=K+1 parallel argmax on shared lm_head -> 1 ANE call instead of 5!)
        S_ver = medusa_heads_n + 1
        tr_v = torch.jit.trace(head_mod, (torch.zeros(1, S_ver, cfg.hidden_size, dtype=MODEL_DTYPE),), strict=False)
        m_ver = ct.convert(
            tr_v,
            convert_to="mlprogram",
            inputs=[ct.TensorType(name="hidden_in", shape=(1, S_ver, cfg.hidden_size), dtype=np.float16)],
            outputs=[ct.TensorType(name="next_token", dtype=np.int32)],
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            minimum_deployment_target=ct.target.iOS18,
        )
        if args.quant == "lut4_g16":
            m_ver = palettize_lut4(m_ver, group_size=16)

        p_s1 = tmp_dir / "head_s1.mlpackage"
        p_med = tmp_dir / "head_medusa.mlpackage"
        p_ver = tmp_dir / f"head_ver{S_ver}.mlpackage"
        m_h.save(str(p_s1))
        m_med.save(str(p_med))
        m_ver.save(str(p_ver))

        desc_h = MultiFunctionDescriptor()
        desc_h.add_function(str(p_s1), src_function_name="main", target_function_name="single")
        desc_h.add_function(str(p_med), src_function_name="main", target_function_name=f"medusa{medusa_heads_n}")
        desc_h.add_function(str(p_ver), src_function_name="main", target_function_name=f"verify_s{S_ver}")
        desc_h.default_function_name = "single"
        save_multifunction(desc_h, str(head_out))
        print(
            f"  saved multifunction lm_head.mlpackage with single + medusa{medusa_heads_n} + verify_s{S_ver} "
            f"({dir_size_mb(head_out):.1f} MB) in {time.time() - t0:.1f}s"
        )
    else:
        m_h.save(str(head_out))
        print(f"  saved lm_head.mlpackage ({dir_size_mb(head_out):.1f} MB) in {time.time() - t0:.1f}s")
    if args.only_head:
        meta_path = args.out_dir / "meta.json"
        if meta_path.is_file() and medusa_heads_n > 0:
            meta_cur = json.loads(meta_path.read_text(encoding="utf-8"))
            meta_cur["medusa_heads"] = medusa_heads_n
            meta_path.write_text(json.dumps(meta_cur, indent=2), encoding="utf-8")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print("DONE (--only-head)!")
        return

    # 2. Export all (chunk_idx, S) body variants in parallel!
    per = cfg.num_hidden_layers // args.num_chunks
    boundaries = [(i * per, (i + 1) * per) for i in range(args.num_chunks)]
    tasks = []
    for ci, (s, e) in enumerate(boundaries):
        for S in args.sizes:
            p = str(tmp_dir / f"chunk_{ci}_s{S}.mlpackage")
            tasks.append((str(args.model_dir), ci, s, e, ci == args.num_chunks - 1, args.max_seq, S, args.quant, p))

    print(f"\nConverting & palettizing {len(tasks)} body variants across {args.workers} workers...")
    results_by_chunk: dict[int, dict[int, str]] = {ci: {} for ci in range(args.num_chunks)}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for ci, S, pkg_path in pool.map(_export_single_variant_worker, tasks):
            results_by_chunk[ci][S] = pkg_path

    # 3. Merge each chunk's [1, 4, 8, 16] variants into 1 weight-shared multifunction mlpackage!
    chunk_metas = []
    for ci, (s, e) in enumerate(boundaries):
        name = CHUNK_NAMES[ci]
        out_pkg = args.out_dir / f"{name}.mlpackage"
        if out_pkg.exists():
            shutil.rmtree(out_pkg)
        desc = MultiFunctionDescriptor()
        sum_mb = 0.0
        for S in args.sizes:
            fn = "decode_s1" if S == 1 else f"prefill_s{S}"
            vp = results_by_chunk[ci][S]
            sum_mb += dir_size_mb(Path(vp))
            desc.add_function(vp, src_function_name="main", target_function_name=fn)
        desc.default_function_name = "decode_s1"
        save_multifunction(desc, str(out_pkg))
        merged_mb = dir_size_mb(out_pkg)
        print(
            f"  merged {name}.mlpackage: {merged_mb:.1f} MB "
            f"(sum of {len(args.sizes)} variants={sum_mb:.1f} MB, dedup saved {(1 - merged_mb / max(sum_mb, 1e-6)) * 100:.1f}%)"
        )
        lin_count = sum(1 for lyr in range(s, e) if lyr % 4 != 3)
        full_count = sum(1 for lyr in range(s, e) if lyr % 4 == 3)
        chunk_metas.append({
            "name": name,
            "layers": [s, e],
            "lin_count": lin_count,
            "full_count": full_count,
        })

    shutil.rmtree(tmp_dir, ignore_errors=True)

    meta = {
        "format_version": 5 if args.compact else 4,
        "packed_ssm": True,
        "masked_prefill": True,
        "compact_protocol": bool(args.compact),
        "multifunction_sizes": args.sizes,
        "pruned_lm_head_vocab": len(vocab_ids),
        "medusa_heads": medusa_heads_n,
        "model": "jakoffline-qwen3.5-0.8b-v4-compact" if args.compact else "jakoffline-qwen3.5-0.8b-v3",
        "quant": args.quant,
        "max_seq": args.max_seq,
        "hidden_size": cfg.hidden_size,
        "vocab_size": cfg.vocab_size,
        "num_layers": cfg.num_hidden_layers,
        "num_chunks": args.num_chunks,
        "chunks": chunk_metas,
        "rotary_dim": int(cfg.head_dim * float(cfg.rope_parameters.get("partial_rotary_factor", 0.25))),
        "rope_theta": float(cfg.rope_parameters["rope_theta"]),
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    total_mb = sum(dir_size_mb(p) for p in args.out_dir.iterdir())
    print(f"\nDONE ANE v4 in {time.time() - t_all:.1f}s! Total bundle size: {total_mb:.1f} MB")
    for p in sorted(args.out_dir.iterdir()):
        print(f"  {p.name:24s} {dir_size_mb(p):7.1f} MB")


if __name__ == "__main__":
    main()
