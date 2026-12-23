#!/usr/bin/env python3
"""Pure-PyTorch LoRA fine-tuner for Qwen/Qwen3.5-0.8B on AMD ROCm (R9700).

Uses /home/debian/ComfyUI/venv/bin/python directly (no extra pip packages needed).
Applies exact Qwen3.5 Jinja tool-calling template and assistant-only loss masking.
Merges LoRA back into a vanilla HF checkpoint ready for convert_hf_to_gguf.py.
"""

import argparse
import json
import math
import re
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

# Dual-GPU host (AMD R9700 + NVIDIA RTX 3080): pin Triton to ROCm HIPDriver
try:
    import triton.runtime.driver as _triton_drv
    from triton.backends.amd.driver import HIPDriver as _HIPDriver
    _triton_drv.set_active(_HIPDriver())
except Exception:
    pass

from assistant import TOOLS

BASE_DIR = Path(__file__).resolve().parent
FINETUNE_DIR = BASE_DIR / "finetune"
MODEL_ID = "Qwen/Qwen3.5-0.8B"


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32, dropout: float = 0.05):
        super().__init__()
        self.base = base
        self.r = r
        self.scaling = alpha / r
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        for p in self.base.parameters():
            p.requires_grad = False

        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        lx = self.drop(x).to(torch.float32)
        delta = (lx @ self.lora_A.t()) @ self.lora_B.t()
        return out + (delta * self.scaling).to(out.dtype)


def inject_lora(model: nn.Module, r: int, alpha: int, dropout: float) -> list[str]:
    targets = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if ".layers." not in name:
            continue
        if "visual" in name or "vision" in name or "lm_head" in name:
            continue
        if module.in_features < 64 or module.out_features < 64:
            continue
        targets.append(name)

    for name in targets:
        parent_name, attr = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        base = getattr(parent, attr)
        setattr(parent, attr, LoRALinear(base, r=r, alpha=alpha, dropout=dropout))
    return targets


def merge_and_strip_lora(model: nn.Module) -> int:
    merged = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, LoRALinear):
            continue
        with torch.no_grad():
            delta = (module.lora_B @ module.lora_A) * module.scaling
            module.base.weight.add_(delta.to(module.base.weight.dtype))
        parent_name, attr = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        setattr(parent, attr, module.base)
        merged += 1
    return merged


def get_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if "lora_A" in k or "lora_B" in k
    }


def load_lora_state_dict(model: nn.Module, sd: dict[str, torch.Tensor]) -> None:
    model_sd = model.state_dict()
    with torch.no_grad():
        for k, v in sd.items():
            model_sd[k].copy_(v.to(model_sd[k].device))


def tokenize_with_assistant_mask(
    tokenizer,
    messages: list[dict],
    max_len: int,
) -> tuple[list[int], list[int], list[str]] | None:
    """Render full Qwen3.5 chat template and mask loss strictly to assistant outputs."""
    full_text = tokenizer.apply_chat_template(
        messages,
        tools=TOOLS,
        enable_thinking=False,
        tokenize=False,
    )
    # Locate every assistant response block: <|im_start|>assistant\n...<|im_end|>
    char_spans: list[tuple[int, int]] = []
    span_texts: list[str] = []
    for m in re.finditer(r"<\|im_start\|>assistant\n(.*?<\|im_end\|>)", full_text, re.DOTALL):
        s_start = m.start(1)
        s_end = m.end(1)
        inner = full_text[s_start:s_end]
        # Skip empty <think>\n\n</think>\n\n injected by enable_thinking=False prompt
        think_prefix = "<think>\n\n</think>\n\n"
        if inner.startswith(think_prefix):
            s_start += len(think_prefix)
        char_spans.append((s_start, s_end))
        span_texts.append(full_text[s_start:s_end])

    if not char_spans:
        return None

    enc = tokenizer(
        full_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    input_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    if len(input_ids) > max_len:
        return None

    labels = [-100] * len(input_ids)
    for t_idx, (ts, te) in enumerate(offsets):
        if te <= ts:
            continue
        for cs, ce in char_spans:
            if te > cs and ts < ce:
                labels[t_idx] = input_ids[t_idx]
                break

    if all(lb == -100 for lb in labels):
        return None
    return input_ids, labels, span_texts


def compute_masked_loss(
    model: nn.Module,
    ids: torch.Tensor,
    attn: torch.Tensor,
    lbl: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Compute cross-entropy via lm_head strictly on unmasked assistant tokens."""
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


def make_adaptive_batches(
    items: list[tuple[list[int], list[int]]],
    pad_id: int,
    shuffle: bool,
    seed: int = 0,
    bs2_max_len: int = 1600,
):
    """Length-bucketed batches: bs=2 for seq<=1600, bs=1 for longer sequences."""
    import random
    rng = random.Random(seed)
    order = list(range(len(items)))
    if shuffle:
        order.sort(key=lambda i: len(items[i][0]) + rng.randint(-48, 48))
    batches_idx: list[list[int]] = []
    i = 0
    while i < len(order):
        idx = order[i]
        if i + 1 < len(order):
            idx2 = order[i + 1]
            if max(len(items[idx][0]), len(items[idx2][0])) <= bs2_max_len:
                batches_idx.append([idx, idx2])
                i += 2
                continue
        batches_idx.append([idx])
        i += 1
    if shuffle:
        rng.shuffle(batches_idx)
    for idxs in batches_idx:
        chunk = [items[j] for j in idxs]
        max_l = max(len(x[0]) for x in chunk)
        # Round to multiples of 128 so ROCm/CK reuses compiled kernels across batches
        max_l = ((max_l + 127) // 128) * 128
        ids_b, mask_b, lbl_b = [], [], []
        for ids, lbl in chunk:
            pad_n = max_l - len(ids)
            ids_b.append(ids + [pad_id] * pad_n)
            mask_b.append([1] * len(ids) + [0] * pad_n)
            lbl_b.append(lbl + [-100] * pad_n)
        yield (
            torch.tensor(ids_b, dtype=torch.long),
            torch.tensor(mask_b, dtype=torch.long),
            torch.tensor(lbl_b, dtype=torch.long),
        )


@torch.no_grad()
def eval_loss(model: nn.Module, val_items: list[tuple[list[int], list[int]]], pad_id: int, device: str) -> float:
    model.eval()
    total_loss = 0.0
    total_toks = 0
    for ids, attn, lbl in make_adaptive_batches(val_items, pad_id, shuffle=False):
        ids, attn, lbl = ids.to(device), attn.to(device), lbl.to(device)
        loss, n_tok = compute_masked_loss(model, ids, attn, lbl)
        if n_tok > 0:
            total_loss += float(loss.item()) * n_tok
            total_toks += n_tok
    model.train()
    return total_loss / max(total_toks, 1)


def copy_extra_hf_files(model_id: str, out_dir: Path) -> None:
    """Copy chat_template.jinja and processor configs so convert_hf_to_gguf.py keeps them."""
    for fname in ["chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json"]:
        dst = out_dir / fname
        if dst.exists():
            continue
        try:
            src = hf_hub_download(model_id, fname)
            shutil.copy2(src, dst)
            print(f"  copied {fname} -> {dst}")
        except Exception as e:
            print(f"  (skip {fname}: {e})")


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA fine-tune Qwen/Qwen3.5-0.8B on TransJakarta dataset")
    parser.add_argument("--train-file", type=Path, default=FINETUNE_DIR / "train.jsonl")
    parser.add_argument("--val-file", type=Path, default=FINETUNE_DIR / "val.jsonl")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--out-dir", type=Path, default=FINETUNE_DIR / "merged_hf")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--eff-batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=2400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'})")

    print(f"Loading tokenizer from {args.model_id} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # Load & tokenize datasets
    def load_jsonl(path: Path) -> list[tuple[list[int], list[int]]]:
        raw = [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]
        out = []
        lengths = []
        dropped = 0
        for idx, row in enumerate(raw):
            tok = tokenize_with_assistant_mask(tokenizer, row["messages"], args.max_len)
            if tok is None:
                dropped += 1
                continue
            ids, lbl, spans = tok
            out.append((ids, lbl))
            lengths.append(len(ids))
            if path == args.train_file and idx < 2:
                print(f"\n[mask check sample {idx}] total_tokens={len(ids)} unmasked_tokens={sum(1 for x in lbl if x != -100)}")
                for s_i, sp in enumerate(spans):
                    print(f"  span {s_i}: {sp[:240]!r}{'...' if len(sp) > 240 else ''}")
        lengths.sort()
        if lengths:
            p50 = lengths[len(lengths) // 2]
            p95 = lengths[int(len(lengths) * 0.95)]
            print(f"Loaded {path.name}: {len(out)} kept, {dropped} dropped | len p50={p50} p95={p95} max={lengths[-1]}")
        return out

    train_items = load_jsonl(args.train_file)
    val_items = load_jsonl(args.val_file)
    assert train_items and val_items, "Empty train or val dataset!"

    print(f"\nLoading base model {args.model_id} (bfloat16) ...")
    t_load = time.perf_counter()
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
    ).to(device)
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    print(f"Model loaded in {time.perf_counter() - t_load:.1f}s")

    # Freeze ALL base parameters first (embed_tokens, lm_head, norms, vision tower, etc.)
    for p in model.parameters():
        p.requires_grad = False

    targets = inject_lora(model, r=args.rank, alpha=args.alpha, dropout=0.05)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Injected LoRA (r={args.rank}, alpha={args.alpha}) into {len(targets)} linear layers.")
    print(f"Trainable params: {n_train:,} / {n_total:,} ({100.0 * n_train / n_total:.2f}%)")
    assert targets and n_train < n_total * 0.05, f"Unexpected trainable ratio: {n_train}/{n_total}"

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_items) / args.eff_batch)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * 0.05))

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    base_val = eval_loss(model, val_items, pad_id, device)
    print(f"\nBaseline val loss (epoch 0): {base_val:.4f}")
    best_val = base_val
    best_lora = get_lora_state_dict(model)

    t_start = time.perf_counter()
    global_step = 0
    model.train()

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        ep_loss_sum = 0.0
        ep_samples = 0
        accum_samples = 0
        optimizer.zero_grad(set_to_none=True)

        micro_batches = list(make_adaptive_batches(train_items, pad_id, shuffle=True, seed=args.seed + epoch))
        for mb_idx, (ids, attn, lbl) in enumerate(micro_batches, start=1):
            bs = int(ids.shape[0])
            ids, attn, lbl = ids.to(device), attn.to(device), lbl.to(device)
            loss, n_tok = compute_masked_loss(model, ids, attn, lbl)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch} mb {mb_idx}: {loss.item()}")
            if n_tok > 0:
                (loss * (bs / args.eff_batch)).backward()
            ep_loss_sum += float(loss.item()) * bs
            ep_samples += bs
            accum_samples += bs

            if accum_samples >= args.eff_batch or mb_idx == len(micro_batches):
                # Rescale final partial accumulation window so gradient scale stays exact
                if accum_samples != args.eff_batch and accum_samples > 0:
                    scale_fix = args.eff_batch / accum_samples
                    for p in trainable:
                        if p.grad is not None:
                            p.grad.mul_(scale_fix)
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                if not torch.isfinite(grad_norm):
                    raise RuntimeError(f"Non-finite grad_norm at step {global_step}: {grad_norm}")
                lr_now = get_lr(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum_samples = 0
                global_step += 1

                if global_step == 2:
                    vram_gb = torch.cuda.max_memory_allocated() / 1024**3 if device == "cuda" else 0.0
                    dt = time.perf_counter() - ep_t0
                    print(f"  [ROCm sanity step 2] loss={loss.item():.4f} grad_norm={float(grad_norm):.4f} peak_vram={vram_gb:.2f} GB elapsed={dt:.1f}s")
                elif global_step % 10 == 0 or mb_idx == len(micro_batches):
                    dt = time.perf_counter() - ep_t0
                    vram_gb = torch.cuda.max_memory_allocated() / 1024**3 if device == "cuda" else 0.0
                    print(f"  ep {epoch} step {global_step}/{total_steps} lr={lr_now:.2e} loss={ep_loss_sum/ep_samples:.4f} vram={vram_gb:.1f}GB elapsed={dt:.0f}s")

        val_l = eval_loss(model, val_items, pad_id, device)
        ep_sec = time.perf_counter() - ep_t0
        print(f"Epoch {epoch}/{args.epochs} done in {ep_sec:.1f}s | train_loss={ep_loss_sum/max(ep_samples,1):.4f} | val_loss={val_l:.4f}")
        if val_l < best_val:
            best_val = val_l
            best_lora = get_lora_state_dict(model)
            print(f"  -> New best val loss: {best_val:.4f}")

    peak_vram = torch.cuda.max_memory_allocated() / 1024**3 if device == "cuda" else 0.0
    print(f"\nTraining complete in {time.perf_counter() - t_start:.1f}s | best_val={best_val:.4f} (baseline {base_val:.4f}) | peak_vram={peak_vram:.2f} GB")

    # Save LoRA adapter backup
    FINETUNE_DIR.mkdir(parents=True, exist_ok=True)
    lora_path = FINETUNE_DIR / "lora_best.pt"
    torch.save(best_lora, lora_path)
    print(f"Saved LoRA weights: {lora_path} ({lora_path.stat().st_size/1024**2:.1f} MB)")

    # Merge best LoRA into base model and save vanilla HF checkpoint
    load_lora_state_dict(model, best_lora)
    merged_n = merge_and_strip_lora(model)
    print(f"Merged and stripped {merged_n} LoRA layers.")
    model.config.use_cache = True

    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.out_dir)
    copy_extra_hf_files(args.model_id, args.out_dir)
    print(f"Saved merged HF checkpoint: {args.out_dir}")


if __name__ == "__main__":
    main()
