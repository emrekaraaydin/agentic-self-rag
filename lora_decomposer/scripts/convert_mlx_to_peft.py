#!/usr/bin/env python3
"""Convert MLX LoRA safetensors to exact HuggingFace PEFT format + verify math.

MLX LoRALinear forward:
    delta_y = scale * ((x @ lora_a) @ lora_b)
    where lora_a: (in_features, r), lora_b: (r, out_features)

PEFT / llama.cpp LoRA forward:
    delta_y = (lora_alpha / r) * ((x @ lora_A.T) @ lora_B.T)
    where lora_A: (r, in_features), lora_B: (out_features, r)

Exact identity mapping:
    lora_A = lora_a.T
    lora_B = lora_b.T
    lora_alpha = scale * r
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlx-adapter", type=Path, required=True)
    parser.add_argument("--train-summary", type=Path, required=True)
    parser.add_argument("--out-peft-dir", type=Path, required=True)
    args = parser.parse_args()

    meta = json.loads(args.train_summary.read_text(encoding="utf-8"))
    rank = int(meta["rank"])
    scale = float(meta["scale"])
    lora_alpha = float(meta["peft_lora_alpha"])
    dropout = float(meta.get("dropout", 0.05))
    target_modules = meta["target_modules"]
    hf_base = meta.get("hf_base_model_id", "Qwen/Qwen2.5-3B-Instruct")

    assert abs((lora_alpha / rank) - scale) < 1e-9, "alpha/r != scale"

    mlx_weights = load_file(str(args.mlx_adapter), device="cpu")
    peft_weights = {}
    pairs_checked = 0

    # Group by prefix to verify exact numerical equivalence
    grouped = {}
    for k, v in mlx_weights.items():
        if k.endswith(".lora_a"):
            prefix = k[: -len(".lora_a")]
            grouped.setdefault(prefix, {})["a"] = v.to(torch.float32)
            peft_key = f"base_model.model.{prefix}.lora_A.weight"
            peft_weights[peft_key] = v.to(torch.float32).T.contiguous()
        elif k.endswith(".lora_b"):
            prefix = k[: -len(".lora_b")]
            grouped.setdefault(prefix, {})["b"] = v.to(torch.float32)
            peft_key = f"base_model.model.{prefix}.lora_B.weight"
            peft_weights[peft_key] = v.to(torch.float32).T.contiguous()
        else:
            raise ValueError(f"Unexpected MLX adapter tensor key: {k}")

    # Mathematical equivalence proof across ALL adapted layers
    torch.manual_seed(0)
    max_err = 0.0
    for prefix, ab in grouped.items():
        assert "a" in ab and "b" in ab, f"Incomplete LoRA pair for {prefix}"
        mlx_a, mlx_b = ab["a"], ab["b"]
        in_dim, r_a = mlx_a.shape
        r_b, out_dim = mlx_b.shape
        assert r_a == rank and r_b == rank, f"Rank mismatch on {prefix}: {mlx_a.shape}, {mlx_b.shape}"

        peft_A = peft_weights[f"base_model.model.{prefix}.lora_A.weight"]
        peft_B = peft_weights[f"base_model.model.{prefix}.lora_B.weight"]
        assert peft_A.shape == (rank, in_dim)
        assert peft_B.shape == (out_dim, rank)

        assert torch.equal(mlx_a, peft_A.T), f"Bit-exact mismatch on {prefix}.lora_A"
        assert torch.equal(mlx_b, peft_B.T), f"Bit-exact mismatch on {prefix}.lora_B"

        x = np.random.default_rng(pairs_checked).standard_normal((4, in_dim))
        y_mlx = scale * ((x @ mlx_a.numpy().astype(np.float64)) @ mlx_b.numpy().astype(np.float64))
        y_peft = (lora_alpha / rank) * (
            (x @ peft_A.numpy().astype(np.float64).T) @ peft_B.numpy().astype(np.float64).T
        )
        err = float(np.abs(y_mlx - y_peft).max())
        if err > max_err:
            max_err = err
        pairs_checked += 1

    assert pairs_checked > 0, "No LoRA pairs found!"
    assert max_err < 1e-10, f"Mathematical equivalence failed! max_err={max_err}"

    args.out_peft_dir.mkdir(parents=True, exist_ok=True)
    save_file(peft_weights, str(args.out_peft_dir / "adapter_model.safetensors"))

    adapter_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": hf_base,
        "r": rank,
        "lora_alpha": lora_alpha,
        "lora_dropout": dropout,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "target_modules": target_modules,
    }
    if meta.get("layers_to_transform") and len(meta["layers_to_transform"]) < meta.get("total_layers", 999):
        adapter_cfg["layers_to_transform"] = meta["layers_to_transform"]
    (args.out_peft_dir / "adapter_config.json").write_text(
        json.dumps(adapter_cfg, indent=2), encoding="utf-8"
    )
    print(
        f"[OK] Converted {pairs_checked} LoRA module pairs ({len(peft_weights)} tensors) "
        f"-> {args.out_peft_dir} | max_abs_diff={max_err:.2e} | r={rank}, alpha={lora_alpha}"
    )


if __name__ == "__main__":
    main()
