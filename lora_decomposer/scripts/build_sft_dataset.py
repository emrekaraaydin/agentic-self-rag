#!/usr/bin/env python3
"""Build stratified train/val ChatML SFT JSONL splits matching exact CRAG decomposer prompt & JSON format."""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

RAG_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAG_ROOT))
from src.prompts.system_prompts import DECOMPOSER_SYSTEM_PROMPT


def to_sft_row(row: dict) -> dict:
    assistant_payload = {
        "is_multi_part": bool(row["is_multi_part"]),
        "sub_queries": [s.strip() for s in row["sub_queries"]],
    }
    return {
        "id": row["id"],
        "category": row["category"],
        "is_multi_part": bool(row["is_multi_part"]),
        "messages": [
            {"role": "system", "content": DECOMPOSER_SYSTEM_PROMPT},
            {"role": "user", "content": f"User question:\n\n{row['question'].strip()}"},
            {"role": "assistant", "content": json.dumps(assistant_payload, ensure_ascii=False)},
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)

    rng = random.Random(args.seed)
    train_rows, val_rows = [], []
    for cat, items in sorted(by_cat.items()):
        rng.shuffle(items)
        n_val = max(1, round(len(items) * args.val_ratio))
        val_rows.extend(items[:n_val])
        train_rows.extend(items[n_val:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, split in [("train.jsonl", train_rows), ("val.jsonl", val_rows)]:
        out_path = args.out_dir / name
        with out_path.open("w", encoding="utf-8") as f:
            for r in split:
                f.write(json.dumps(to_sft_row(r), ensure_ascii=False) + "\n")

    summary = {
        "total": len(rows),
        "train": len(train_rows),
        "val": len(val_rows),
        "train_multi_part_true": sum(1 for r in train_rows if r["is_multi_part"]),
        "train_multi_part_false": sum(1 for r in train_rows if not r["is_multi_part"]),
        "val_multi_part_true": sum(1 for r in val_rows if r["is_multi_part"]),
        "val_multi_part_false": sum(1 for r in val_rows if not r["is_multi_part"]),
        "categories": {k: len(v) for k, v in sorted(by_cat.items())},
    }
    (args.out_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
