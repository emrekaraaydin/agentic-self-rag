#!/usr/bin/env python3
"""Train Qwen/Qwen2.5-3B-Instruct LoRA adapter on 16 GB Apple Silicon (PyTorch MPS + PEFT).

Implements exact ChatML assistant-only (-100) label masking without TRL's Qwen2.5 newline bug,
verifies masking & token lengths before training, and emits standard HF PEFT adapter files
compatible with Ollama v0.33.1 ADAPTER or llama.cpp convert_lora_to_gguf.py.
"""
import argparse
import gc
import json
import time
from pathlib import Path
from typing import Dict, List

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"


def _extract_ids(template_out) -> List[int]:
    if isinstance(template_out, dict) or hasattr(template_out, "input_ids"):
        ids = template_out["input_ids"]
    else:
        ids = template_out
    if ids and isinstance(ids[0], list):
        return list(ids[0])
    return list(ids)


class AssistantOnlyChatDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_length: int = 1024):
        self.samples: List[Dict[str, List[int]]] = []
        max_seen = 0
        truncated = 0

        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            msgs = row["messages"]
            assert len(msgs) == 3 and msgs[2]["role"] == "assistant"

            prefix_ids = _extract_ids(
                tokenizer.apply_chat_template(
                    msgs[:2], tokenize=True, add_generation_prompt=True
                )
            )
            full_ids = _extract_ids(
                tokenizer.apply_chat_template(
                    msgs, tokenize=True, add_generation_prompt=False
                )
            )
            if full_ids[: len(prefix_ids)] != prefix_ids:
                raise RuntimeError(
                    f"ChatML prefix mismatch on {row.get('id')}: "
                    f"prefix len={len(prefix_ids)}, full len={len(full_ids)}"
                )
            max_seen = max(max_seen, len(full_ids))
            if len(full_ids) > max_length:
                truncated += 1
                continue

            labels = [-100] * len(prefix_ids) + full_ids[len(prefix_ids) :]
            self.samples.append(
                {
                    "input_ids": full_ids,
                    "attention_mask": [1] * len(full_ids),
                    "labels": labels,
                }
            )

        print(
            f"[Dataset] {path.name}: loaded={len(self.samples)}, "
            f"max_tokens={max_seen}, skipped_over_{max_length}={truncated}"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self.samples[idx]


class DynamicPadCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            attention_mask.append(f["attention_mask"] + [0] * pad_len)
            labels.append(f["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=-1)
    args = parser.parse_args()

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = AssistantOnlyChatDataset(args.train, tokenizer, max_length=args.max_length)
    val_ds = AssistantOnlyChatDataset(args.val, tokenizer, max_length=args.max_length)

    # Mandatory loss-mask sanity check (per SKILL.md)
    sample0 = train_ds[0]
    unmasked_ids = [t for t, l in zip(sample0["input_ids"], sample0["labels"]) if l != -100]
    decoded_target = tokenizer.decode(unmasked_ids, skip_special_tokens=False)
    print(f"[Mask Sanity Check] unmasked_tokens={len(unmasked_ids)} / {len(sample0['input_ids'])}")
    print(f"[Mask Sanity Check] decoded_target={decoded_target!r}")
    assert decoded_target.lstrip().startswith('{"is_multi_part"'), (
        f"Assistant-only loss mask leaked prompt tokens! Got: {decoded_target!r}"
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="mps",
    )
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, peft_config)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    eval_strat = "no" if args.max_steps > 0 else "epoch"
    save_strat = "no" if args.max_steps > 0 else "epoch"

    training_args = TrainingArguments(
        output_dir=str(args.out_dir / "checkpoints"),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=4,
        weight_decay=0.01,
        max_grad_norm=0.3,
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_pin_memory=False,
        dataloader_num_workers=0,
        eval_strategy=eval_strat,
        save_strategy=save_strat,
        load_best_model_at_end=(args.max_steps <= 0),
        metric_for_best_model="eval_loss",
        save_total_limit=2,
        logging_steps=5,
        report_to="none",
        seed=42,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DynamicPadCollator(tokenizer.pad_token_id),
        processing_class=tokenizer,
    )

    train_result = trainer.train()
    eval_metrics = trainer.evaluate() if args.max_steps <= 0 else {}

    adapter_dir = args.out_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "model_id": MODEL_ID,
        "adapter_dir": str(adapter_dir),
        "elapsed_sec": elapsed,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "rank": args.rank,
        "alpha": args.alpha,
        "epochs": args.epochs,
        "lr": args.lr,
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_metrics,
        "log_history": trainer.state.log_history,
    }
    (args.out_dir / "train_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"[DONE] Saved PEFT adapter to {adapter_dir} in {elapsed}s")
    print(json.dumps({"train": train_result.metrics, "eval": eval_metrics}, indent=2))

    del trainer, model
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
