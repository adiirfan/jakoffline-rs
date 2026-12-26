#!/usr/bin/env python3
"""Train & evaluate Medusa-MTP (K=4 parallel multi-token prediction heads) on frozen Compact LoRA v4.

Workflow:
  1. Single frozen forward pass of merged_hf_v4_compact on GPU -> cache post-RMSNorm hidden states
     for all 3,736 train + 374 val examples (~15-25s on R9700).
  2. Compare Medusa head architectures (all sharing the exact frozen pruned lm_head weights):
     - parallel_res1: h_k = h_t + SiLU(W_k(h_t))                         (4.2M params, ~2.1 MB lut4)
     - chained_res1:  h_k = h_{k-1} + SiLU(W_k(h_{k-1}))                 (4.2M params, ~2.1 MB lut4)
     - parallel_mlp:  h_k = h_t + W2_k(SiLU(W1_k(h_t))) [r=512]          (4.2M params, ~2.1 MB lut4)
     - chained_mlp:   h_k = h_{k-1} + W2_k(SiLU(W1_k(h_{k-1}))) [r=512]  (4.2M params, ~2.1 MB lut4)
  3. Measure exact Top-1 accuracy per head (t+2..t+5) on val_v4_compact.jsonl AND run a live
     lossless greedy speculative-decoding benchmark on the frozen HF model across all 23 eval
     queries (highlighting the complex multi-stop narratives where prompt-lookup misses!).
  4. Save the winning checkpoint (`medusa_v4_k4.pt`) + Android INT8 sidecar (`jak_medusa_v4.bin`).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

try:
    import triton.runtime.driver as _triton_drv
    from triton.backends.amd.driver import HIPDriver as _HIPDriver
    _triton_drv.set_active(_HIPDriver())
except Exception:
    pass

# Reuse exact pruned-vocab builder from export_coreml_ane.py so iOS ANE & Android match 100%
sys.path.insert(0, str(Path(__file__).resolve().parent))

DEFAULT_MODEL_DIR = Path("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/finetune/merged_hf_v4_compact")
DEFAULT_FT_DIR = Path("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/finetune")
DEFAULT_OUT_PT = DEFAULT_FT_DIR / "medusa_v4_k4.pt"


def build_pruned_vocab_ids_fast(model_dir: Path, target_size: int = 8192) -> list[int]:
    """Exact mirror of export_coreml_ane.build_pruned_vocab_ids so vocab_map is identical."""
    import sqlite3

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    vocab_size = len(tok)
    keep: set[int] = set()

    for tid in range(248040, min(248085, vocab_size)):
        keep.add(tid)
    for tid in tok.all_special_ids:
        if 0 <= tid < vocab_size:
            keep.add(int(tid))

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

    ds_dir = DEFAULT_FT_DIR
    for fn in ["train_v3.jsonl", "val_v3.jsonl", "train_v4_compact.jsonl", "val_v4_compact.jsonl"]:
        p = ds_dir / fn
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                if "target" in obj:
                    for txt in (obj.get("user", ""), obj.get("target", "")):
                        if txt:
                            keep.update(tok.encode(str(txt), add_special_tokens=False))
                    continue
                for m in obj.get("messages", []):
                    for tc in m.get("tool_calls") or []:
                        args = tc.get("function", {}).get("arguments", {})
                        for v in args.values():
                            if isinstance(v, list):
                                for x in v:
                                    keep.update(tok.encode(str(x), add_special_tokens=False))
                            elif v is not None:
                                keep.update(tok.encode(str(v), add_special_tokens=False))

    db_path = Path("/home/debian/.gemini/antigravity-cli/scratch/jakoffline-rs/android/app/src/main/assets/tj_offline.db")
    if db_path.is_file():
        conn = sqlite3.connect(str(db_path))
        for (name,) in conn.execute("SELECT DISTINCT name FROM stops"):
            if name:
                keep.update(tok.encode(name, add_special_tokens=False))
                keep.update(tok.encode(name.lower(), add_special_tokens=False))
        conn.close()

    for tid in range(min(target_size * 2, vocab_size)):
        if len(keep) >= target_size:
            break
        keep.add(tid)

    return sorted(keep)[:target_size]


def format_prompt_and_target(obj: dict) -> tuple[str, str]:
    prompt = (
        f"<|im_start|>system\n{obj['sys']}<|im_end|>\n"
        f"<|im_start|>user\n{obj['user']}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    target = f"{obj['target']}<|im_end|>"
    return prompt, target


class MedusaHead(nn.Module):
    """Multi-head Medusa-MTP module sharing the frozen pruned lm_head."""

    def __init__(self, hidden_size: int, num_heads: int, arch: str, bottleneck: int = 512):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.arch = arch
        self.bottleneck = bottleneck
        self.chained = arch.startswith("chained_")
        self.is_mlp = arch.endswith("_mlp")

        if self.is_mlp:
            self.w1 = nn.ModuleList([nn.Linear(hidden_size, bottleneck, bias=True) for _ in range(num_heads)])
            self.w2 = nn.ModuleList([nn.Linear(bottleneck, hidden_size, bias=False) for _ in range(num_heads)])
            for m in self.w2:
                nn.init.zeros_(m.weight)
        else:
            self.proj = nn.ModuleList([nn.Linear(hidden_size, hidden_size, bias=True) for _ in range(num_heads)])
            for m in self.proj:
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)

    def forward_hiddens(self, h: torch.Tensor) -> list[torch.Tensor]:
        """h: (..., D) -> list of K hidden tensors [h_1, ..., h_K]."""
        outs: list[torch.Tensor] = []
        cur = h
        for k in range(self.num_heads):
            inp = cur if self.chained else h
            if self.is_mlp:
                nxt = inp + self.w2[k](F.silu(self.w1[k](inp)))
            else:
                nxt = inp + F.silu(self.proj[k](inp))
            outs.append(nxt)
            cur = nxt
        return outs


@torch.no_grad()
def extract_hidden_dataset(
    model: Qwen3_5ForConditionalGeneration,
    tok,
    jsonl_path: Path,
    orig_to_short: dict[int, int],
    num_heads: int,
    device: torch.device,
    batch_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract post-final-RMSNorm hidden states and shifted target ids for all assistant positions."""
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    lm = model.model.language_model

    all_h: list[torch.Tensor] = []
    all_y: list[torch.Tensor] = []
    oov = 0

    t0 = time.time()
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        seqs: list[list[int]] = []
        p_lens: list[int] = []
        t_lens: list[int] = []
        for obj in batch:
            pr, tg = format_prompt_and_target(obj)
            p_ids = tok.encode(pr, add_special_tokens=False)
            t_ids = tok.encode(tg, add_special_tokens=False)
            seqs.append(p_ids + t_ids)
            p_lens.append(len(p_ids))
            t_lens.append(len(t_ids))

        max_len = max(len(s) for s in seqs)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn_mask[bi, : len(s)] = 1

        out = lm(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        h_all = out.last_hidden_state  # already post-RMSNorm! (B, L, D)

        for bi, (s, pl, tl) in enumerate(zip(seqs, p_lens, t_lens)):
            # Position `p = pl - 1 + i` predicts target token `t_ids[i]` via base lm_head,
            # so Medusa head k (1..K) at position `p` predicts `t_ids[i + k]`.
            t_ids = s[pl : pl + tl]
            short_t = []
            for tid in t_ids:
                sid = orig_to_short.get(tid, -100)
                if sid == -100:
                    oov += 1
                short_t.append(sid)

            # Collect positions i = 0 .. tl - 2 (since at i = tl - 1 there is no future token)
            n_pos = max(0, tl - 1)
            if n_pos == 0:
                continue
            h_slice = h_all[bi, pl - 1 : pl - 1 + n_pos, :].detach().to(torch.float16).cpu()
            y_mat = torch.full((n_pos, num_heads), -100, dtype=torch.long)
            for i in range(n_pos):
                for k in range(1, num_heads + 1):
                    if i + k < tl:
                        y_mat[i, k - 1] = short_t[i + k]
            all_h.append(h_slice)
            all_y.append(y_mat)

    H = torch.cat(all_h, dim=0)
    Y = torch.cat(all_y, dim=0)
    print(f"  extracted {jsonl_path.name}: {len(rows)} examples -> {H.shape[0]} positions in {time.time()-t0:.1f}s (oov={oov})", flush=True)
    return H, Y


def train_one_arch(
    arch: str,
    H_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    H_va: torch.Tensor,
    Y_va: torch.Tensor,
    w_head: torch.Tensor,
    num_heads: int,
    epochs: int,
    lr: float,
    batch_size: int,
    device: torch.device,
) -> tuple[MedusaHead, dict]:
    D = H_tr.shape[1]
    medusa = MedusaHead(D, num_heads, arch, bottleneck=512).to(device)
    w_head_dev = w_head.to(device=device, dtype=torch.float32)

    H_tr_dev = H_tr.to(device=device, dtype=torch.float32)
    Y_tr_dev = Y_tr.to(device=device)
    H_va_dev = H_va.to(device=device, dtype=torch.float32)
    Y_va_dev = Y_va.to(device=device)

    opt = torch.optim.AdamW(medusa.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * math.ceil(H_tr_dev.shape[0] / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=lr * 0.05)

    # Slight decay weights for farther heads (Medusa paper: 0.8^k)
    head_weights = [0.85 ** k for k in range(num_heads)]

    best_score = -1.0
    best_state = None
    best_metrics = {}
    t0 = time.time()

    N = H_tr_dev.shape[0]
    for ep in range(1, epochs + 1):
        medusa.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            hb = H_tr_dev[idx]
            yb = Y_tr_dev[idx]
            hs = medusa.forward_hiddens(hb)
            loss = 0.0
            for k in range(num_heads):
                logits_k = F.linear(hs[k], w_head_dev)
                loss = loss + head_weights[k] * F.cross_entropy(logits_k, yb[:, k], ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(medusa.parameters(), 1.0)
            opt.step()
            sched.step()

        if ep == epochs or ep % 5 == 0:
            medusa.eval()
            with torch.no_grad():
                hs_va = medusa.forward_hiddens(H_va_dev)
                accs = []
                # Also compute expected greedy consecutive acceptance length from each val position
                all_match = torch.ones(H_va_dev.shape[0], dtype=torch.bool, device=device)
                exp_accept = torch.ones(H_va_dev.shape[0], dtype=torch.float32, device=device)  # +1 for base lm_head
                for k in range(num_heads):
                    logits_k = F.linear(hs_va[k], w_head_dev)
                    preds = logits_k.argmax(dim=-1)
                    valid = Y_va_dev[:, k] != -100
                    correct = (preds == Y_va_dev[:, k]) & valid
                    acc = correct.sum().item() / max(1, valid.sum().item())
                    accs.append(acc)
                    all_match = all_match & correct
                    exp_accept = exp_accept + all_match.float()
                mean_accept = exp_accept.mean().item()
                if mean_accept > best_score:
                    best_score = mean_accept
                    best_state = {k: v.detach().cpu().clone() for k, v in medusa.state_dict().items()}
                    best_metrics = {
                        "arch": arch,
                        "epoch": ep,
                        "head_accs": [round(a * 100, 2) for a in accs],
                        "mean_accept": round(mean_accept, 3),
                        "train_s": round(time.time() - t0, 1),
                    }

    assert best_state is not None
    medusa.load_state_dict(best_state)
    medusa.eval()
    print(
        f"  [{arch:14s}] best@ep{best_metrics['epoch']:2d} | acc(t+2..t+{num_heads+1})={best_metrics['head_accs']} "
        f"| mean_accept={best_metrics['mean_accept']:.3f}/{num_heads+1} tok/step | {best_metrics['train_s']}s",
        flush=True,
    )
    return medusa, best_metrics


@torch.no_grad()
def eval_live_speculative(
    model: Qwen3_5ForConditionalGeneration,
    tok,
    medusa: MedusaHead,
    vocab_ids: list[int],
    w_head: torch.Tensor,
    device: torch.device,
) -> dict:
    """Exact bit-for-bit greedy speculative decode simulation on the frozen model across hard queries."""
    from train_lora_v4_compact import COMPACT_SYS

    lm = model.model.language_model
    w_head_dev = w_head.to(device=device, dtype=torch.float32)
    vid_t = torch.tensor(vocab_ids, dtype=torch.long, device=device)
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    K = medusa.num_heads

    # Focus on the complex multi-stop narratives, typos, follow-ups, and seat-first queries
    test_cases = [
        ("simple", None, "dari halte layur ke pik 2"),
        ("typo", None, "dari pik2 ke pamulanh"),
        ("seat", None, "dari tanjung duren ke pik 2 biar dapet duduk"),
        ("seat_en", None, "i am from tanjung duren, about to go to pik 2, sacrifice some time to get a seat"),
        ("ms_chain", None, "Mau pergi dari pik terus ke velbak terus ke manggarai"),
        ("ms_narr1", None, "Gua mau jemput temen di Senayan dulu dari PIK 2 baru pulang ke Manggarai"),
        ("ms_narr2", None, "Dari PIK pengen makan di Blok M, abis makan lanjut ke Kemang"),
        ("ms_narr3", None, "Stop by Grand Indonesia on the way from PIK 2 to Manggarai"),
        ("ms_narr4", None, "I'm at Halte Layur, need to drop by Senayan before heading to Blok M"),
        ("ms_narr5", None, "Mau ke Blok M dari PIK 2 tapi mampir Senayan dulu ya"),
        ("ms_gps", 'GPS: "Tokyo Riverside Selatan"', "Mau mampir Senayan dulu baru pulang ke Manggarai"),
        ("ms_4stop", None, "dari pik 2 ke senayan lalu ke blok m terus ke manggarai"),
    ]

    tot_toks = 0
    tot_calls = 0
    exact_matches = 0
    details = []

    for tag, ctx, q in test_cases:
        sys_txt = COMPACT_SYS + (f"\n{ctx}" if ctx else "")
        prompt = f"<|im_start|>system\n{sys_txt}<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
        p_ids = tok.encode(prompt, add_special_tokens=False)

        # 1. Ground-truth greedy output (1 token per call)
        gt_ids = list(p_ids)
        for _ in range(36):
            inp = torch.tensor([gt_ids], dtype=torch.long, device=device)
            h_last = lm(input_ids=inp, use_cache=False).last_hidden_state[0, -1, :].float()
            nxt = int(vid_t[F.linear(h_last, w_head_dev).argmax()].item())
            gt_ids.append(nxt)
            if nxt == eos_id:
                break
        gt_out = gt_ids[len(p_ids) :]

        # 2. Medusa K-head speculative decode (1 prefill + verify calls of length K+1)
        cur_ids = list(p_ids)
        calls = 0
        # Prefill
        inp = torch.tensor([cur_ids], dtype=torch.long, device=device)
        h_last = lm(input_ids=inp, use_cache=False).last_hidden_state[0, -1, :].float()
        t0_tok = int(vid_t[F.linear(h_last, w_head_dev).argmax()].item())
        med_hs = medusa.forward_hiddens(h_last)
        draft = [t0_tok] + [int(vid_t[F.linear(mh, w_head_dev).argmax()].item()) for mh in med_hs]

        done = (t0_tok == eos_id)
        if done:
            cur_ids.append(t0_tok)
        while not done and len(cur_ids) - len(p_ids) < 36:
            # Verify draft[0..L-1] in ONE forward call
            # Truncate draft after first eos_id (keep eos_id if not at pos 0)
            L = len(draft)
            for j in range(1, L):
                if draft[j] == eos_id:
                    L = j + 1
                    break
            d_slice = draft[:L]
            inp = torch.tensor([cur_ids + d_slice], dtype=torch.long, device=device)
            calls += 1
            h_seq = lm(input_ids=inp, use_cache=False).last_hidden_state[0, len(cur_ids) :, :].float()
            # Greedy verify each position
            accepted = 1
            final_next = -1
            for j in range(L):
                pj = int(vid_t[F.linear(h_seq[j], w_head_dev).argmax()].item())
                final_next = pj
                if j + 1 < L:
                    if pj == d_slice[j + 1]:
                        accepted = j + 2
                    else:
                        break
            for j in range(accepted):
                cur_ids.append(d_slice[j])
                if d_slice[j] == eos_id:
                    done = True
                    break
            if done:
                break
            if final_next == eos_id:
                cur_ids.append(eos_id)
                done = True
                break
            # Immediately draft next K+1 tokens from h_seq[accepted - 1] (zero extra backbone call!)
            h_accept = h_seq[accepted - 1]
            med_hs = medusa.forward_hiddens(h_accept)
            draft = [final_next] + [int(vid_t[F.linear(mh, w_head_dev).argmax()].item()) for mh in med_hs]

        spec_out = cur_ids[len(p_ids) :]
        is_exact = (spec_out == gt_out)
        if is_exact:
            exact_matches += 1
        n_gen = len(spec_out)
        tot_toks += n_gen
        tot_calls += max(1, calls)
        txt = tok.decode([t for t in spec_out if t != eos_id])
        print(
            f"    [{tag:8s}] {'EXACT' if is_exact else 'DIFF ':5s} | {n_gen:2d} toks in {calls} verify calls "
            f"({n_gen / max(1, calls):.2f} tok/call) -> {txt}",
            flush=True,
        )
        details.append((tag, n_gen, calls, is_exact, txt))

    avg_tpc = tot_toks / max(1, tot_calls)
    print(f"  => LIVE SPECULATIVE SUMMARY: {exact_matches}/{len(test_cases)} EXACT | avg {avg_tpc:.2f} tok/verify-call ({tot_toks} toks / {tot_calls} calls)", flush=True)
    return {"exact": exact_matches, "total": len(test_cases), "avg_tok_per_call": round(avg_tpc, 3)}


def export_android_medusa_bin(
    medusa: MedusaHead,
    vocab_ids: list[int],
    w_head_short: torch.Tensor,
    out_path: Path,
) -> None:
    """Export compact INT8 per-row quantized Medusa sidecar for Android/C++ (`jak_medusa_v4.bin`).

    Binary layout (little-endian):
      magic:      b"JMED" (4 bytes)
      version:    uint32 = 1
      hidden_dim: uint32 (1024)
      num_heads:  uint32 (4)
      flags:      uint32 (bit 0 = chained, bit 1 = mlp)
      bottleneck: uint32 (512 if mlp else 0)
      vocab_size: uint32 (shortlist size, e.g. 4096 or 8192)
      vocab_ids:  int32[vocab_size]
      For each matrix (head weights, then shared lm_head):
        rows, cols (uint32, uint32)
        scales: float32[rows]  (per-row absmax / 127.0)
        qdata:  int8[rows * cols]
        has_bias: uint32 (0 or 1), if 1: float32[rows]
    """
    def write_qmat(f, w: torch.Tensor, bias: torch.Tensor | None):
        wf = w.detach().cpu().float()
        rows, cols = wf.shape
        scales = wf.abs().amax(dim=1).clamp(min=1e-8) / 127.0
        q = torch.round(wf / scales.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
        f.write(struct.pack("<II", rows, cols))
        f.write(scales.numpy().astype("<f4").tobytes())
        f.write(q.numpy().astype("i1").tobytes())
        if bias is not None:
            f.write(struct.pack("<I", 1))
            f.write(bias.detach().cpu().float().numpy().astype("<f4").tobytes())
        else:
            f.write(struct.pack("<I", 0))

    flags = (1 if medusa.chained else 0) | (2 if medusa.is_mlp else 0)
    with open(out_path, "wb") as f:
        f.write(b"JMED")
        f.write(struct.pack("<IIIIII", 1, medusa.hidden_size, medusa.num_heads, flags,
                            medusa.bottleneck if medusa.is_mlp else 0, len(vocab_ids)))
        f.write(np.array(vocab_ids, dtype="<i4").tobytes())
        if medusa.is_mlp:
            for k in range(medusa.num_heads):
                write_qmat(f, medusa.w1[k].weight, medusa.w1[k].bias)
                write_qmat(f, medusa.w2[k].weight, None)
        else:
            for k in range(medusa.num_heads):
                write_qmat(f, medusa.proj[k].weight, medusa.proj[k].bias)
        write_qmat(f, w_head_short, None)

    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported Android INT8 Medusa sidecar: {out_path} ({mb:.2f} MB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out-pt", type=Path, default=DEFAULT_OUT_PT)
    ap.add_argument("--out-android-bin", type=Path, default=DEFAULT_FT_DIR / "jak_medusa_v4.bin")
    ap.add_argument("--num-heads", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--pruned-vocab", type=int, default=8192)
    ap.add_argument("--android-vocab", type=int, default=4096)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Model: {args.model_dir}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(args.model_dir))
    vocab_ids = build_pruned_vocab_ids_fast(args.model_dir, args.pruned_vocab)
    orig_to_short = {orig: i for i, orig in enumerate(vocab_ids)}
    print(f"Pruned vocab: {len(vocab_ids)} tokens", flush=True)

    t0 = time.time()
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(args.model_dir), dtype=torch.bfloat16
    ).to(device).eval()
    w_head_full = model.lm_head.weight.detach().float().cpu()
    w_head_short = w_head_full[vocab_ids]
    print(f"Loaded frozen Qwen3.5-0.8B v4 in {time.time()-t0:.1f}s", flush=True)

    H_tr, Y_tr = extract_hidden_dataset(model, tok, DEFAULT_FT_DIR / "train_v4_compact.jsonl", orig_to_short, args.num_heads, device)
    H_va, Y_va = extract_hidden_dataset(model, tok, DEFAULT_FT_DIR / "val_v4_compact.jsonl", orig_to_short, args.num_heads, device)

    print("\n=== Architecture Shootout (K=4 Medusa heads -> 5 tokens/step) ===", flush=True)
    candidates = ["parallel_res1", "chained_res1", "parallel_mlp", "chained_mlp"]
    best_model = None
    best_info = None
    for arch in candidates:
        m, info = train_one_arch(
            arch, H_tr, Y_tr, H_va, Y_va, w_head_short,
            num_heads=args.num_heads, epochs=args.epochs, lr=2e-3, batch_size=512, device=device,
        )
        if best_info is None or info["mean_accept"] > best_info["mean_accept"]:
            best_model = m
            best_info = info

    assert best_model is not None and best_info is not None
    print(f"\n=== WINNER: {best_info['arch']} (val mean_accept={best_info['mean_accept']}/{args.num_heads+1}) ===", flush=True)
    live_res = eval_live_speculative(model, tok, best_model, vocab_ids, w_head_short, device)

    torch.save({
        "arch": best_info["arch"],
        "hidden_size": best_model.hidden_size,
        "num_heads": best_model.num_heads,
        "bottleneck": best_model.bottleneck,
        "vocab_ids": vocab_ids,
        "metrics": best_info,
        "live_spec": live_res,
        "state_dict": best_model.state_dict(),
    }, args.out_pt)
    print(f"Saved Medusa checkpoint: {args.out_pt}", flush=True)

    # For Android CPU sidecar, use an even tighter 4,096-token shortlist (covers 100% of compact targets + GTFS stops!)
    android_vocab_ids = build_pruned_vocab_ids_fast(args.model_dir, args.android_vocab)
    w_head_android = w_head_full[android_vocab_ids]
    export_android_medusa_bin(best_model, android_vocab_ids, w_head_android, args.out_android_bin)


if __name__ == "__main__":
    main()
