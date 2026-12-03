#!/usr/bin/env python3
"""Fast, memory-safe 4-bit MLX QLoRA fine-tuning for CRAG decompose_query_node.

Optimized for 16 GB Apple Silicon (0 swap, ~4-6 GB peak Metal RAM):
- Base model: mlx-community/Qwen2.5-3B-Instruct-4bit (~1.75 GB)
- LoRA r=16, scale=1.0 (exact PEFT equivalent: r=16, lora_alpha=16)
- Configurable top-N layers (default 18 of 36 -> zero backward in layers 0..17)
- Mathematically exact sliced lm_head (skips ~72% of 151k-vocab logits on masked prompt)
- 2-bucket fixed padding + @mx.compile for fused Metal throughput
- Strict assistant-only loss masking + numerical equivalence check + best-val checkpointing
"""

import argparse
import json
import math
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers, print_trainable_parameters


LORA_KEYS = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]


def load_chat_jsonl(path: Path, tokenizer):
    """Tokenize ChatML JSONL and compute exact assistant-only offset."""
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            messages = row["messages"]
            assert messages[-1]["role"] == "assistant", f"Last role must be assistant: {row.get('id')}"
            full_ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False)
            prompt_ids = tokenizer.apply_chat_template(
                messages[:-1], tokenize=True, add_generation_prompt=True, return_dict=False
            )
            if hasattr(full_ids, "input_ids"):
                full_ids = full_ids["input_ids"]
            if hasattr(prompt_ids, "input_ids"):
                prompt_ids = prompt_ids["input_ids"]
            assert full_ids[: len(prompt_ids)] == prompt_ids, (
                f"Prompt prefix mismatch on {row.get('id')}: {len(prompt_ids)} vs {len(full_ids)}"
            )
            offset = len(prompt_ids)
            assert len(full_ids) > offset + 2, f"Empty assistant turn on {row.get('id')}"
            items.append((full_ids, offset))
    return items


def make_bucketed_batch(samples, buckets=(288, 352, 400, 448), max_seq_length: int = 1024):
    """Pad batch to one of a few fixed bucket lengths so @mx.compile reuses compiled graphs."""
    seqs = [s[0][:max_seq_length] for s in samples]
    offsets = [s[1] for s in samples]
    lengths = [len(x) for x in seqs]
    need = max(lengths)
    max_len = None
    for b in buckets:
        if need <= b:
            max_len = b
            break
    if max_len is None:
        max_len = min(max_seq_length, 32 * ((need + 31) // 32))
    arr = np.zeros((len(seqs), max_len), dtype=np.int32)
    for i, seq in enumerate(seqs):
        arr[i, : len(seq)] = seq
    return (
        mx.array(arr),
        mx.array(offsets, dtype=mx.int32),
        mx.array(lengths, dtype=mx.int32),
    )


def make_loss_fn(slice_start: int):
    """Build exact assistant-only cross-entropy that slices hidden states before lm_head."""

    def assistant_only_loss(model, batch, offsets, lengths):
        inputs = batch[:, :-1]
        targets = batch[:, 1:]
        hidden = model.model(inputs)
        # Every target at index t < slice_start has step (t+1) <= slice_start < min(offsets),
        # so its mask is identically 0. Slicing before lm_head yields exact identical gradients.
        hidden_tail = hidden[:, slice_start:, :]
        targets_tail = targets[:, slice_start:]
        if model.args.tie_word_embeddings:
            logits = model.model.embed_tokens.as_linear(hidden_tail)
        else:
            logits = model.lm_head(hidden_tail)
        steps = mx.arange(slice_start + 1, targets.shape[1] + 1)
        mask = mx.logical_and(steps >= offsets[:, None], steps < lengths[:, None])
        ce = nn.losses.cross_entropy(logits, targets_tail, reduction="none") * mask
        ntoks = mask.sum()
        return ce.astype(mx.float32).sum() / mx.maximum(ntoks, 1), ntoks

    return assistant_only_loss


def evaluate_val(model, val_items, loss_fn, max_seq_length: int = 1024):
    """Exact token-weighted validation loss over ALL validation items."""
    model.eval()
    total_ce = 0.0
    total_toks = 0
    # Batch val items in groups of 4 for fast eval (no remainder dropped)
    sorted_val = sorted(val_items, key=lambda x: len(x[0]))
    for i in range(0, len(sorted_val), 4):
        mb = sorted_val[i : i + 4]
        batch, offsets, lengths = make_bucketed_batch(mb, max_seq_length=max_seq_length)
        loss, ntoks = loss_fn(model, batch, offsets, lengths)
        mx.eval(loss, ntoks)
        t = int(ntoks.item())
        total_ce += float(loss.item()) * t
        total_toks += t
    model.train()
    return total_ce / max(total_toks, 1), total_toks


def save_adapters(model, out_file: Path):
    weights = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(out_file), weights)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mlx-community/Qwen2.5-3B-Instruct-4bit")
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--val-file", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--num-layers", type=int, default=18, help="Top N layers (-1 for all)")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # Sensible 1.5 GB allocator cache cap so Metal reuses buffers without hitting swap
    mx.set_cache_limit(1536 * 1024 * 1024)

    t_start = time.perf_counter()
    print(f"[INFO] Loading 4-bit MLX base model: {args.model}", flush=True)
    model, tokenizer = load(args.model)
    total_layers = len(model.layers)

    print("[INFO] Tokenizing train & val datasets...", flush=True)
    train_items = load_chat_jsonl(args.train_file, tokenizer)
    val_items = load_chat_jsonl(args.val_file, tokenizer)
    max_tr = max(len(x[0]) for x in train_items)
    max_va = max(len(x[0]) for x in val_items)
    min_offset = min(min(x[1] for x in train_items), min(x[1] for x in val_items))
    slice_start = max(0, min_offset - 1)
    print(
        f"[INFO] train={len(train_items)} (max_tok={max_tr}), val={len(val_items)} (max_tok={max_va}), "
        f"min_prompt_off={min_offset}, lm_head_slice_start={slice_start}",
        flush=True,
    )

    loss_fn = make_loss_fn(slice_start)

    # Sanity-check exact assistant-only loss mask + numerical equivalence to full lm_head on sample 0
    s0_ids, s0_off = train_items[0]
    b0, o0, l0 = make_bucketed_batch([train_items[0]], max_seq_length=args.max_seq_length)
    targets0 = np.array(b0[0, 1:])
    steps0 = np.arange(1, len(targets0) + 1)
    mask0 = (steps0 >= int(o0[0].item())) & (steps0 < int(l0[0].item()))
    unmasked_ids = targets0[mask0].tolist()
    decoded_unmasked = tokenizer.decode(unmasked_ids, skip_special_tokens=False)
    print(
        f"[MASK_CHECK] sample0 total_tok={len(s0_ids)} prompt_off={s0_off} "
        f"unmasked_tok={len(unmasked_ids)} decoded={decoded_unmasked!r}",
        flush=True,
    )
    assert decoded_unmasked.startswith("{"), f"Mask misaligned! Got: {decoded_unmasked[:80]!r}"
    assert "User question:" not in decoded_unmasked, "Prompt leaked into unmasked targets!"

    # Verify sliced lm_head loss == full lm_head loss
    l_sliced, t_sliced = loss_fn(model, b0, o0, l0)
    full_logits = model(b0[:, :-1])
    full_steps = mx.arange(1, b0.shape[1])
    full_mask = mx.logical_and(full_steps >= o0[:, None], full_steps < l0[:, None])
    l_full = (nn.losses.cross_entropy(full_logits, b0[:, 1:], reduction="none") * full_mask).astype(mx.float32).sum() / full_mask.sum()
    mx.eval(l_sliced, t_sliced, l_full)
    diff = abs(float(l_sliced.item()) - float(l_full.item()))
    print(
        f"[SLICE_CHECK] full_loss={float(l_full.item()):.6f} sliced_loss={float(l_sliced.item()):.6f} diff={diff:.2e}",
        flush=True,
    )
    assert diff < 1e-4, f"Sliced lm_head mismatch: diff={diff}"
    del full_logits
    mx.clear_cache()

    # Freeze base model & attach LoRA to top N layers across 7 projections
    model.freeze()
    lora_cfg = {
        "rank": args.rank,
        "scale": args.scale,
        "dropout": args.dropout,
        "keys": LORA_KEYS,
    }
    linear_to_lora_layers(model, num_layers=args.num_layers, config=lora_cfg, use_dora=False)
    if args.grad_checkpoint:
        grad_checkpoint(model.layers[0])
    print_trainable_parameters(model)

    # Pre-sort training set by length into length-homogeneous micro-batches
    sorted_train = sorted(train_items, key=lambda x: len(x[0]))
    base_micro_batches = [
        sorted_train[k : k + args.batch_size]
        for k in range(0, len(sorted_train), args.batch_size)
    ]
    steps_per_epoch = len(base_micro_batches)
    updates_per_epoch = math.ceil(steps_per_epoch / args.grad_accum)
    total_updates = updates_per_epoch * args.epochs
    warmup_updates = max(3, int(round(0.06 * total_updates)))
    decay_updates = max(1, total_updates - warmup_updates)

    warmup_sched = optim.schedulers.linear_schedule(0.0, args.lr, warmup_updates)
    cosine_sched = optim.schedulers.cosine_decay(args.lr, decay_updates, end=args.min_lr)
    lr_sched = optim.schedulers.join_schedules([warmup_sched, cosine_sched], [warmup_updates])

    optimizer = optim.AdamW(learning_rate=lr_sched, weight_decay=args.weight_decay)
    loss_and_grad = nn.value_and_grad(model, loss_fn)

    # Compile forward+backward micro-batch step
    fb_state = [model.state, mx.random.state]

    @partial(mx.compile, inputs=fb_state, outputs=fb_state)
    def compiled_fb(batch, offsets, lengths):
        return loss_and_grad(model, batch, offsets, lengths)

    # Baseline validation before training
    val0, val_toks = evaluate_val(model, val_items, loss_fn, args.max_seq_length)
    print(
        f"[VAL] epoch=0.00 update=0 val_loss={val0:.4f} val_ppl={math.exp(val0):.3f} "
        f"val_toks={val_toks} peak_mem={mx.get_peak_memory()/1e9:.2f}GB",
        flush=True,
    )

    best_val = float("inf")
    best_update = 0
    history = [{"epoch": 0.0, "update": 0, "val_loss": round(val0, 5)}]
    eval_interval_updates = max(1, updates_per_epoch // 2)

    global_update = 0
    model.train()

    for epoch in range(1, args.epochs + 1):
        mb_order = rng.permutation(len(base_micro_batches))

        accum_grads = None
        accum_count = 0
        accum_loss_sum = 0.0
        accum_toks = 0
        t_upd = time.perf_counter()

        for mb_pos, mb_id in enumerate(mb_order, start=1):
            mb = base_micro_batches[mb_id]
            batch, offsets, lengths = make_bucketed_batch(mb, max_seq_length=args.max_seq_length)
            (lval, ntoks), grads = compiled_fb(batch, offsets, lengths)
            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)
            mx.eval(lval, ntoks, accum_grads)

            t_cnt = int(ntoks.item())
            accum_loss_sum += float(lval.item()) * t_cnt
            accum_toks += t_cnt
            accum_count += 1

            is_last_mb = mb_pos == len(mb_order)
            if accum_count == args.grad_accum or is_last_mb:
                inv = 1.0 / accum_count
                mean_grads = tree_map(lambda g: g * inv, accum_grads)
                clipped_grads, grad_norm = optim.clip_grad_norm(mean_grads, max_norm=args.max_grad_norm)
                optimizer.update(model, clipped_grads)
                mx.eval(model.state, optimizer.state, grad_norm)

                global_update += 1
                tr_loss = accum_loss_sum / max(accum_toks, 1)
                dt = time.perf_counter() - t_upd
                cur_lr = float(optimizer.learning_rate.item())
                frac_epoch = (epoch - 1) + mb_pos / len(mb_order)

                if global_update == 1 or global_update % 5 == 0 or is_last_mb:
                    print(
                        f"[TRAIN] epoch={frac_epoch:.2f} update={global_update}/{total_updates} "
                        f"loss={tr_loss:.4f} grad_norm={float(grad_norm.item()):.3f} "
                        f"lr={cur_lr:.2e} step_s={dt:.2f}s peak_mem={mx.get_peak_memory()/1e9:.2f}GB",
                        flush=True,
                    )

                accum_grads = None
                accum_count = 0
                accum_loss_sum = 0.0
                accum_toks = 0
                t_upd = time.perf_counter()

                if global_update % eval_interval_updates == 0 or is_last_mb:
                    mx.clear_cache()
                    vloss, _ = evaluate_val(model, val_items, loss_fn, args.max_seq_length)
                    is_best = vloss < best_val
                    tag = " *BEST*" if is_best else ""
                    print(
                        f"[VAL] epoch={frac_epoch:.2f} update={global_update}/{total_updates} "
                        f"val_loss={vloss:.4f} val_ppl={math.exp(vloss):.3f} "
                        f"peak_mem={mx.get_peak_memory()/1e9:.2f}GB{tag}",
                        flush=True,
                    )
                    history.append(
                        {
                            "epoch": round(frac_epoch, 3),
                            "update": global_update,
                            "train_loss": round(tr_loss, 5),
                            "val_loss": round(vloss, 5),
                            "lr": cur_lr,
                        }
                    )
                    if is_best:
                        best_val = vloss
                        best_update = global_update
                        save_adapters(model, args.out_dir / "best_adapters.safetensors")
                    mx.clear_cache()

    save_adapters(model, args.out_dir / "final_adapters.safetensors")

    active_layers = total_layers if args.num_layers <= 0 else min(args.num_layers, total_layers)
    layers_adapted = list(range(total_layers - active_layers, total_layers))

    total_sec = round(time.perf_counter() - t_start, 2)
    meta = {
        "engine": "mlx-lm-4bit-qlora-compiled-sliced",
        "mlx_base_model": args.model,
        "hf_base_model_id": "Qwen/Qwen2.5-3B-Instruct",
        "total_layers": total_layers,
        "num_layers_adapted": active_layers,
        "layers_to_transform": layers_adapted,
        "rank": args.rank,
        "scale": args.scale,
        "peft_lora_alpha": args.scale * args.rank,
        "dropout": args.dropout,
        "target_modules": [k.split(".")[-1] for k in LORA_KEYS],
        "lora_keys": LORA_KEYS,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "train_rows": len(train_items),
        "val_rows": len(val_items),
        "baseline_val_loss": round(val0, 5),
        "best_val_loss": round(best_val, 5),
        "best_update": best_update,
        "total_updates": global_update,
        "peak_mem_gb": round(mx.get_peak_memory() / 1e9, 3),
        "elapsed_sec": total_sec,
        "history": history,
    }
    (args.out_dir / "train_summary.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(
        f"[DONE] Training complete in {total_sec}s | val_loss {val0:.4f} -> best {best_val:.4f} "
        f"(update {best_update}) | peak_mem={meta['peak_mem_gb']}GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
