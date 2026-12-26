#!/usr/bin/env python3
"""Build ultra-compact 1-line route dataset (v4) and fine-tune Qwen3.5-0.8B LoRA v4 on AMD R9700.

Compact protocol (eliminates 39 boilerplate XML/think tokens -> 2-call ~45-55ms ANE inference!):
  System: Extract Jakarta transit route as: origin|destination or origin|destination|flags (W:wp1;wp2, S, B, T:HH:MM). Keep exact stop names & prior origin/dest on follow-ups.
  Optional context line:
    GPS: "<nearest stop>"
    Prior: origin="<prior_o>", destination="<prior_d>"
  User: <query>
  Assistant: <origin>|<destination>[|W:<wp1>;<wp2>][|T:<HH:MM>][|B][|S]<|im_end|>
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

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

from train_lora import (
    MODEL_ID,
    copy_extra_hf_files,
    get_lora_state_dict,
    inject_lora,
    load_lora_state_dict,
    merge_and_strip_lora,
)

COMPACT_SYS = (
    "Extract Jakarta transit route as: origin|destination or origin|destination|flags "
    "(W:wp1;wp2, S, B, T:HH:MM). Keep exact stop names & prior origin/dest on follow-ups."
)


def format_compact_target(args: dict) -> str | None:
    origin = str(args.get("origin") or "").strip()
    dest = str(args.get("destination") or args.get("place") or "").strip()
    if not origin or not dest:
        return None
    parts = [origin, dest]

    wps_raw = args.get("waypoints")
    if wps_raw:
        if isinstance(wps_raw, list):
            wps = [str(w).strip() for w in wps_raw if str(w).strip()]
        else:
            wps = [w.strip() for w in str(wps_raw).replace(";", "|").split("|") if w.strip()]
        if wps:
            parts.append("W:" + ";".join(wps))

    t_val = str(args.get("time") or "").strip()
    if t_val and ":" in t_val:
        parts.append("T:" + t_val)

    brt = args.get("brt_only")
    if brt is True or (isinstance(brt, str) and brt.lower() == "true"):
        parts.append("B")

    seat = args.get("prefer_seat")
    if seat is True or (isinstance(seat, str) and seat.lower() == "true"):
        parts.append("S")

    return "|".join(parts)


def extract_context_from_sys(sys_content: str) -> tuple[str | None, tuple[str, str] | None]:
    import re
    gps = None
    prior = None
    m_gps = re.search(r'User GPS nearest stop:\s*"([^"]+)"', sys_content)
    if m_gps:
        gps = m_gps.group(1).strip()
    m_pr = re.search(r'Prior route:\s*origin="([^"]+)",\s*destination="([^"]+)"', sys_content)
    if m_pr:
        prior = (m_pr.group(1).strip(), m_pr.group(2).strip())
    return gps, prior


def build_compact_records(src_jsonl: Path) -> list[dict]:
    """Convert every find_route turn (single, GPS, multi-turn follow-up, multi-stop, seat-first) into compact 1-line records."""
    records: list[dict] = []
    for line in src_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        msgs = obj.get("messages", [])
        sys_txt = ""
        for m in msgs:
            if m.get("role") == "system":
                sys_txt = m.get("content", "")
                break
        sys_gps, sys_prior = extract_context_from_sys(sys_txt)

        cur_prior = sys_prior
        last_user = None
        for m in msgs:
            role = m.get("role")
            if role == "user":
                last_user = (m.get("content") or "").strip()
            elif role == "assistant" and m.get("tool_calls"):
                tc = m["tool_calls"][0]
                fn = tc.get("function", {})
                if fn.get("name") != "find_route":
                    continue
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        continue
                target = format_compact_target(args)
                if not target or not last_user:
                    continue

                ctx_sys = COMPACT_SYS
                if cur_prior is not None:
                    ctx_sys += f'\nPrior: origin="{cur_prior[0]}", destination="{cur_prior[1]}"'
                elif sys_gps is not None:
                    ctx_sys += f'\nGPS: "{sys_gps}"'

                records.append({
                    "sys": ctx_sys,
                    "user": last_user,
                    "target": target,
                    "category": obj.get("category", "unknown"),
                })

                # Advance prior route for subsequent follow-up turns in this conversation!
                o = str(args.get("origin") or "").strip()
                d = str(args.get("destination") or "").strip()
                if o and d:
                    cur_prior = (o, d)
    return records


def add_targeted_multistop_and_followup_aug(records: list[dict], seed: int = 42) -> list[dict]:
    """Add focused variations for 2-waypoint chains, explicit follow-ups, typos, and seat-first phrasing."""
    rng = random.Random(seed)
    extra = []
    chains = [
        ("PIK 2", "Senayan", "Blok M", "Manggarai"),
        ("Halte Layur", "Senayan", "Blok M", "Kemang"),
        ("Tanjung Duren", "Grogol", "Bundaran HI", "Blok M"),
        ("Pulo Gadung", "Harmoni", "Monas", "Kota"),
        ("PIK", "Petamburan", "Velbak", "Lebak Bulus"),
        ("Blok M", "Senayan", "Sudirman", "Grand Indonesia"),
        ("Cawang", "Kuningan", "Dukuh Atas", "Kota"),
        ("Kampung Melayu", "Manggarai", "Sudirman", "PIK 2"),
        ("Kalideres", "Grogol", "Semanggi", "Blok M"),
        ("Pluit", "Harmoni", "Sarinah", "Blok M"),
        ("Bekasi", "Cawang", "Pancoran", "Blok M"),
        ("Depok", "Manggarai", "Dukuh Atas", "Senayan"),
    ]
    templates_2wp = [
        "dari {o} ke {w1} lalu ke {w2} terus ke {d}",
        "Mau pergi dari {o} terus ke {w1} terus ke {w2} terus ke {d}",
        "from {o} to {w1} then {w2} then {d}",
        "dari {o} mampir {w1} sama {w2} dulu baru ke {d}",
        "Dari {o} ke {d} lewat {w1} lalu {w2}",
    ]
    for o, w1, w2, d in chains:
        for tpl in templates_2wp:
            for lower_case in (False, True):
                q = tpl.format(o=o, w1=w1, w2=w2, d=d)
                tgt = f"{o}|{d}|W:{w1};{w2}"
                if lower_case:
                    q = q.lower()
                    tgt = f"{o.lower()}|{d.lower()}|W:{w1.lower()};{w2.lower()}"
                extra.append({"sys": COMPACT_SYS, "user": q, "target": tgt, "category": "aug_2wp"})

    # Explicit follow-up destination swaps & seat follow-ups matching runtime Prior: format
    follow_pairs = [
        ("PIK 2", "Halim Perdana Kusuma", "how about going to manggarai?", "PIK 2|manggarai"),
        ("Shelter PIK 2", "Kemang", "kalo ke manggarai?", "Shelter PIK 2|manggarai"),
        ("Blok M", "Kemang", "kalo ke manggarai?", "Blok M|manggarai"),
        ("Halte Layur", "PIK 2", "kalo ke blok m gimana?", "Halte Layur|blok m"),
        ("Tanjung Duren", "PIK 2", "kalo biar dapet duduk gimana?", "Tanjung Duren|PIK 2|S"),
        ("Halte Layur", "PIK 2", "biar dapet duduk gimana?", "Halte Layur|PIK 2|S"),
        ("Tanjung Duren", "PIK 2", "prefer seat instead", "Tanjung Duren|PIK 2|S"),
        ("Blok M", "Kota", "kalo pulangnya gimana?", "Kota|Blok M"),
        ("Halte Layur", "PIK 2", "how about going back?", "PIK 2|Halte Layur"),
        ("Tanjung Duren", "PIK 2", "kalo BRT aja?", "Tanjung Duren|PIK 2|B"),
    ]
    for po, pd, q, tgt in follow_pairs * 4:
        extra.append({
            "sys": f'{COMPACT_SYS}\nPrior: origin="{po}", destination="{pd}"',
            "user": q,
            "target": tgt,
            "category": "aug_followup",
        })

    rng.shuffle(extra)
    return records + extra


def render_and_tokenize(tokenizer, rec: dict) -> tuple[list[int], list[int]]:
    prompt = (
        f"<|im_start|>system\n{rec['sys']}<|im_end|>\n"
        f"<|im_start|>user\n{rec['user']}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    target = f"{rec['target']}<|im_end|>"
    p_ids = tokenizer.encode(prompt, add_special_tokens=False)
    t_ids = tokenizer.encode(target, add_special_tokens=False)
    ids = p_ids + t_ids
    labels = [-100] * len(p_ids) + t_ids
    return ids, labels


def make_batches(items: list[tuple[list[int], list[int]]], pad_id: int, batch_size: int, shuffle: bool, seed: int):
    rng = random.Random(seed)
    order = list(range(len(items)))
    if shuffle:
        order.sort(key=lambda i: len(items[i][0]) + rng.randint(-12, 12))
    chunks = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        rng.shuffle(chunks)
    for idxs in chunks:
        max_l = max(len(items[j][0]) for j in idxs)
        max_l = ((max_l + 15) // 16) * 16
        ids_b, mask_b, lbl_b = [], [], []
        for j in idxs:
            ids, lbl = items[j]
            pad_n = max_l - len(ids)
            ids_b.append(ids + [pad_id] * pad_n)
            mask_b.append([1] * len(ids) + [0] * pad_n)
            lbl_b.append(lbl + [-100] * pad_n)
        yield (
            torch.tensor(ids_b, dtype=torch.long),
            torch.tensor(mask_b, dtype=torch.long),
            torch.tensor(lbl_b, dtype=torch.long),
        )


def compute_loss(model, ids, attn, lbl):
    h = model.model.language_model(input_ids=ids, attention_mask=attn).last_hidden_state
    sh = h[:, :-1, :]
    sl = lbl[:, 1:]
    mask = sl != -100
    n_tok = int(mask.sum().item())
    if n_tok == 0:
        return h.sum() * 0.0, 0
    logits = model.lm_head(sh[mask])
    loss = F.cross_entropy(logits.float(), sl[mask])
    return loss, n_tok


@torch.no_grad()
def eval_val(model, val_items, pad_id, device):
    model.eval()
    tot_l, tot_t = 0.0, 0
    for ids, attn, lbl in make_batches(val_items, pad_id, batch_size=16, shuffle=False, seed=0):
        ids, attn, lbl = ids.to(device), attn.to(device), lbl.to(device)
        loss, n = compute_loss(model, ids, attn, lbl)
        tot_l += float(loss.item()) * n
        tot_t += n
    model.train()
    return tot_l / max(tot_t, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", type=Path, default=Path("/home/debian/.gemini/antigravity-cli/scratch/tj-offline-poc/finetune"))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    train_recs = build_compact_records(args.src_dir / "train_v3.jsonl")
    train_recs = add_targeted_multistop_and_followup_aug(train_recs)
    val_recs = build_compact_records(args.src_dir / "val_v3.jsonl")

    (args.src_dir / "train_v4_compact.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_recs) + "\n", encoding="utf-8"
    )
    (args.src_dir / "val_v4_compact.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_recs) + "\n", encoding="utf-8"
    )
    print(f"Built compact v4 dataset: train={len(train_recs)} examples, val={len(val_recs)} examples", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    train_items = [render_and_tokenize(tokenizer, r) for r in train_recs]
    val_items = [render_and_tokenize(tokenizer, r) for r in val_recs]
    max_tlen = max(len(x[0]) for x in train_items)
    avg_tlen = sum(len(x[0]) for x in train_items) / len(train_items)
    print(f"Tokenized: avg_len={avg_tlen:.1f}, max_len={max_tlen} (fits easily in max_seq=160!)", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to(device)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad = False
    targets = inject_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=0.05)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Injected LoRA into {len(targets)} layers ({sum(p.numel() for p in lora_params)/1e6:.2f}M trainable params) on {device}", flush=True)

    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_items) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(10, total_steps // 15)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_val = float("inf")
    best_sd = None
    step = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss, ep_toks = 0.0, 0
        ep_t0 = time.time()
        for ids, attn, lbl in make_batches(train_items, pad_id, args.batch_size, shuffle=True, seed=ep * 1337):
            ids, attn, lbl = ids.to(device), attn.to(device), lbl.to(device)
            opt.zero_grad(set_to_none=True)
            loss, n_tok = compute_loss(model, ids, attn, lbl)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            sched.step()
            step += 1
            ep_loss += float(loss.item()) * n_tok
            ep_toks += n_tok
        val_l = eval_val(model, val_items, pad_id, device)
        tr_l = ep_loss / max(ep_toks, 1)
        print(f"Epoch {ep}/{args.epochs} ({time.time()-ep_t0:.1f}s) | train_loss={tr_l:.4f} | val_loss={val_l:.4f}", flush=True)
        if val_l < best_val:
            best_val = val_l
            best_sd = get_lora_state_dict(model)

    assert best_sd is not None
    lora_out = args.src_dir / "lora_best_v4_compact.pt"
    torch.save(best_sd, lora_out)
    load_lora_state_dict(model, best_sd)
    n_merged = merge_and_strip_lora(model)
    merged_dir = args.src_dir / "merged_hf_v4_compact"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True)
    model.cpu().save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)
    copy_extra_hf_files(MODEL_ID, merged_dir)
    print(f"Merged {n_merged} LoRA modules -> {merged_dir} (best_val={best_val:.4f}) in {time.time()-t0:.1f}s!", flush=True)

    # Quick sanity generation check on 8 tough prompts!
    model.to(device).eval()
    sanity = [
        (COMPACT_SYS, "dari halte layur ke pik 2"),
        (COMPACT_SYS, "dari tanjung duren ke pik 2"),
        (COMPACT_SYS, "dari tanjung duren ke pik 2 biar dapet duduk"),
        (COMPACT_SYS, "Mau pergi dari pik terus ke velbak terus ke manggarai"),
        (COMPACT_SYS, "dari pik 2 ke senayan lalu ke blok m terus ke manggarai"),
        (COMPACT_SYS + '\nGPS: "Tokyo Riverside Selatan"', "Mau ke velbak"),
        (COMPACT_SYS + '\nPrior: origin="PIK 2", destination="Halim Perdana Kusuma"', "how about going to manggarai?"),
        (COMPACT_SYS + '\nPrior: origin="Tanjung Duren", destination="PIK 2"', "kalo biar dapet duduk gimana?"),
    ]
    print("\n=== SANITY CHECK (Compact LoRA v4) ===", flush=True)
    for sys_p, u_p in sanity:
        prompt = f"<|im_start|>system\n{sys_p}<|im_end|>\n<|im_start|>user\n{u_p}<|im_end|>\n<|im_start|>assistant\n"
        inp = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=32, do_sample=False, pad_token_id=pad_id)
        gen = tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=False)
        print(f"  {u_p:60s} => {gen!r}", flush=True)


if __name__ == "__main__":
    main()
