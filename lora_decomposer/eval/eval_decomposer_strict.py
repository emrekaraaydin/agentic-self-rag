#!/usr/bin/env python3
"""Strict semantic & extractive fidelity benchmark for CRAG Decomposer.

Supports:
  1. Offline strict re-audit of existing eval JSONs (7B, raw 3B, LoRA v1).
  2. Live evaluation of Two-Stage llama-server Multi-LoRA (Adapter 0: Router -> Adapter 1: Splitter).
  3. Live evaluation of single-stage llama-server or Ollama models.
"""

import argparse
import json
import os
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

RAG_ROOT = Path(__file__).resolve().parents[2]
_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument("--scripts-dir", type=Path, default=None)
_pre_args, _ = _pre_parser.parse_known_args()

_default_scripts_dir = (
    os.getenv("CRAG_SCRIPTS_DIR")
    or str(RAG_ROOT.parent / "<external_dir>" / "evals" / "crag-lora-decomposer" / "scripts")
)
RS_SCRIPTS = _pre_args.scripts_dir if _pre_args.scripts_dir is not None else Path(_default_scripts_dir)
if not RS_SCRIPTS.exists():
    RS_SCRIPTS = RAG_ROOT / "lora_decomposer" / "scripts"
sys.path.insert(0, str(RS_SCRIPTS))

from validate_two_adapter_data import (
    ROUTER_SYSTEM_PROMPT,
    SPLITTER_SYSTEM_PROMPT,
    citation_present,
    detect_statutes,
    extract_all_numbers,
    extract_cfr_tokens,
    extract_subpara_citations,
    normalize_text,
    novel_vocab_metrics,
)

SINGLE_PART_SUBCATS = {
    "direct_factoid",
    "lexical_mismatch",
    "false_premise",
    "in_domain_unanswerable",
    "out_of_domain",
}
MULTI_PART_SUBCATS = {
    "cross_doc_multi_hop",
    "intra_doc_multi_hop",
}


def score_strict(item: Dict[str, Any], pred: Dict[str, Any]) -> Dict[str, Any]:
    """Strict deterministic fidelity scorer catching citation drops, hallucinations, and vocab drift."""
    q = item["question"]
    subcat = item.get("subcategory", "")
    is_mp = pred.get("is_multi_part")
    sqs = [str(s).strip() for s in (pred.get("sub_queries") or []) if str(s).strip()]

    expected_mp = False if subcat in SINGLE_PART_SUBCATS else True
    mp_match = (is_mp == expected_mp)

    low_sqs = [s.lower() for s in sqs]
    has_dup = len(low_sqs) != len(set(low_sqs))
    count_ok = (len(sqs) == 1) if not is_mp else (2 <= len(sqs) <= 3)

    verbatim_ok = (len(sqs) == 1 and sqs[0].strip() == q.strip()) if not expected_mp else None

    # Citation, number, statute & extractive fidelity checks (critical on multi-part!)
    sq_joined = " ".join(sqs)
    sq_norm = normalize_text(sq_joined)

    cfr_cits = extract_cfr_tokens(q)
    subpara_cits = extract_subpara_citations(q)
    all_cits = sorted(cfr_cits | subpara_cits)
    missing_cits = [c for c in all_cits if not citation_present(c, sq_norm)]

    q_nums = extract_all_numbers(q)
    sq_nums = extract_all_numbers(sq_joined)
    missing_nums = sorted(q_nums - sq_nums)
    hallucinated_nums = sorted(sq_nums - q_nums)

    q_statutes = detect_statutes(q)
    sq_statutes = detect_statutes(sq_joined)
    missing_statutes = sorted(q_statutes - sq_statutes) if q_statutes else []
    hallucinated_statutes = sorted(sq_statutes - q_statutes)

    # Cross-doc purity: each sub-query targets <=1 corpus statute AND >=2 focused sub-queries
    xdoc_clean_split = None
    if subcat == "cross_doc_multi_hop":
        per_sq_st = [detect_statutes(s) for s in sqs]
        pure_each = all(len(st) == 1 for st in per_sq_st) and len(sqs) >= 2
        xdoc_clean_split = bool(
            is_mp
            and count_ok
            and not has_dup
            and not missing_statutes
            and not hallucinated_statutes
            and pure_each
        )

    novel_ratio, novel_words = novel_vocab_metrics(q, sqs) if is_mp else (0.0, [])

    # Overall strict pass for multi-part:
    # - correct is_multi_part=True, 2<=count<=3, no dup, 0 missing statutes/citations/numbers,
    #   0 hallucinated statutes/numbers, novel_vocab_ratio <= 0.25, and pure xdoc split (if xdoc)
    strict_mp_pass = None
    if expected_mp:
        strict_mp_pass = bool(
            mp_match
            and count_ok
            and not has_dup
            and not missing_statutes
            and not hallucinated_statutes
            and not missing_cits
            and not missing_nums
            and not hallucinated_nums
            and novel_ratio <= 0.25
            and (xdoc_clean_split if subcat == "cross_doc_multi_hop" else True)
        )

    return {
        "expected_multi_part": expected_mp,
        "multi_part_match": mp_match,
        "verbatim_ok": verbatim_ok,
        "count_ok": count_ok,
        "has_duplicate": has_dup,
        "missing_statutes": missing_statutes,
        "hallucinated_statutes": hallucinated_statutes,
        "missing_citations": missing_cits,
        "missing_numbers": missing_nums,
        "hallucinated_numbers": hallucinated_nums,
        "novel_vocab_ratio": novel_ratio,
        "novel_words": novel_words[:8],
        "xdoc_clean_split": xdoc_clean_split,
        "strict_mp_pass": strict_mp_pass,
    }


def summarize_records(label: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    valid = [r for r in records if not r.get("error")]
    lats = [r["latency_ms"] for r in records if r.get("latency_ms") is not None]
    single = [r for r in valid if r["subcategory"] in SINGLE_PART_SUBCATS]
    multi = [r for r in valid if r["subcategory"] not in SINGLE_PART_SUBCATS]
    xdoc = [r for r in valid if r["subcategory"] == "cross_doc_multi_hop"]
    intra = [r for r in valid if r["subcategory"] == "intra_doc_multi_hop"]

    return {
        "label": label,
        "total": len(records),
        "valid": len(valid),
        "binary_routing_acc": f"{sum(1 for r in valid if r['strict']['multi_part_match'])}/{len(valid)}",
        "single_part_acc": f"{sum(1 for r in single if r['strict']['multi_part_match'])}/{len(single)}",
        "single_verbatim_acc": f"{sum(1 for r in single if r['strict']['verbatim_ok'])}/{len(single)}",
        "multi_strict_pass": f"{sum(1 for r in multi if r['strict']['strict_mp_pass'])}/{len(multi)}",
        "xdoc_strict_pass": f"{sum(1 for r in xdoc if r['strict']['strict_mp_pass'])}/{len(xdoc)}",
        "intra_strict_pass": f"{sum(1 for r in intra if r['strict']['strict_mp_pass'])}/{len(intra)}",
        "missing_citation_or_num_errs": sum(
            1 for r in multi if r["strict"]["missing_citations"] or r["strict"]["missing_numbers"]
        ),
        "hallucinated_num_errs": sum(1 for r in multi if r["strict"]["hallucinated_numbers"]),
        "high_novel_vocab_errs": sum(1 for r in multi if r["strict"]["novel_vocab_ratio"] > 0.25),
        "count_rule_violations": sum(1 for r in valid if not r["strict"]["count_ok"]),
        "latency_ms_mean": round(statistics.mean(lats), 1) if lats else 0.0,
        "latency_ms_median": round(statistics.median(lats), 1) if lats else 0.0,
    }


def _post_json(url: str, payload: Dict[str, Any], timeout: float = 60.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


ROUTER_SCHEMA = {
    "type": "object",
    "properties": {"is_multi_part": {"type": "boolean"}},
    "required": ["is_multi_part"],
    "additionalProperties": False,
}

SPLITTER_SCHEMA = {
    "type": "object",
    "properties": {
        "sub_queries": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 2,
            "maxItems": 3,
        }
    },
    "required": ["sub_queries"],
    "additionalProperties": False,
}


def eval_two_stage_llama_server(
    base_url: str,
    router_lora_id: int,
    splitter_lora_id: int,
    items: List[Dict[str, Any]],
    out_path: Path,
    label: str = "two_stage_llama_server",
    splitter_scale: float = 1.0,
):
    endpoint = f"{base_url.rstrip('/')}/v1/chat/completions"

    def _call(sys_prompt: str, question: str, lora_id: int, schema: Dict[str, Any], max_tokens: int) -> Tuple[Dict[str, Any], float]:
        t0 = time.perf_counter()
        lora_selector = [
            {"id": router_lora_id, "scale": 1.0 if lora_id == router_lora_id else 0.0},
            {"id": splitter_lora_id, "scale": splitter_scale if lora_id == splitter_lora_id else 0.0},
        ]
        payload = {
            "model": "qwen2.5-3b",
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "lora": lora_selector,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "plan", "strict": True, "schema": schema},
            },
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"User question:\n\n{question}"},
            ],
        }
        resp = _post_json(endpoint, payload)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        content = resp["choices"][0]["message"]["content"]
        return json.loads(content), dt_ms

    # Warmup both adapters
    _call(ROUTER_SYSTEM_PROMPT, "What is GDPR Article 1?", router_lora_id, ROUTER_SCHEMA, 24)
    _call(SPLITTER_SYSTEM_PROMPT, "Compare GDPR Article 13 and Article 14.", splitter_lora_id, SPLITTER_SCHEMA, 160)

    records = []
    router_lats, splitter_lats = [], []
    for item in items:
        q = item["question"]
        err = None
        pred = {"is_multi_part": None, "sub_queries": []}
        r_ms = 0.0
        s_ms = 0.0
        try:
            r_out, r_ms = _call(ROUTER_SYSTEM_PROMPT, q, router_lora_id, ROUTER_SCHEMA, 24)
            router_lats.append(r_ms)
            is_mp = bool(r_out["is_multi_part"])
            if not is_mp:
                pred = {"is_multi_part": False, "sub_queries": [q]}
            else:
                s_out, s_ms = _call(SPLITTER_SYSTEM_PROMPT, q, splitter_lora_id, SPLITTER_SCHEMA, 256)
                splitter_lats.append(s_ms)
                sqs = [str(x).strip() for x in s_out.get("sub_queries", []) if str(x).strip()]
                pred = {"is_multi_part": True, "sub_queries": sqs}
        except Exception as exc:
            err = str(exc)

        lat_ms = round(r_ms + s_ms, 1)
        strict = score_strict(item, pred) if err is None else {"error": True}
        records.append({
            "id": item["id"],
            "category": item.get("category"),
            "subcategory": item.get("subcategory"),
            "question": q,
            "pred": pred,
            "error": err,
            "router_ms": round(r_ms, 1),
            "splitter_ms": round(s_ms, 1),
            "latency_ms": lat_ms,
            "strict": strict,
        })

    summary = summarize_records(label, records)
    summary["router_ms_mean"] = round(statistics.mean(router_lats), 1) if router_lats else 0.0
    summary["splitter_ms_mean"] = round(statistics.mean(splitter_lats), 1) if splitter_lats else 0.0
    out_path.write_text(json.dumps({"summary": summary, "records": records}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def eval_router_only_llama_server(
    base_url: str,
    router_lora_id: int,
    lora_scale: float,
    items: List[Dict[str, Any]],
    out_path: Path,
    label: str = "router_only_llama_server",
):
    """Evaluate Adapter 1 (Router) alone — or base 3B when lora_scale=0.0 — on binary routing."""
    endpoint = f"{base_url.rstrip('/')}/v1/chat/completions"

    def _call(question: str) -> Tuple[Dict[str, Any], float]:
        t0 = time.perf_counter()
        payload = {
            "model": "qwen2.5-3b",
            "temperature": 0.0,
            "max_tokens": 24,
            "lora": [{"id": router_lora_id, "scale": lora_scale}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "route", "strict": True, "schema": ROUTER_SCHEMA},
            },
            "messages": [
                {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                {"role": "user", "content": f"User question:\n\n{question}"},
            ],
        }
        resp = _post_json(endpoint, payload)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        content = resp["choices"][0]["message"]["content"]
        return json.loads(content), dt_ms

    # Warmup
    _call("What is GDPR Article 1?")

    records = []
    lats = []
    by_subcat: Dict[str, List[bool]] = {}
    tp = tn = fp = fn = 0
    for item in items:
        q = item["question"]
        subcat = item.get("subcategory", "")
        if subcat in SINGLE_PART_SUBCATS:
            expected_mp = False
        elif subcat in MULTI_PART_SUBCATS:
            expected_mp = True
        else:
            raise ValueError(f"Unknown subcategory in eval set: {subcat!r} (id={item.get('id')})")

        err = None
        pred_mp = None
        lat_ms = 0.0
        try:
            r_out, lat_ms = _call(q)
            pred_mp = bool(r_out["is_multi_part"])
            lats.append(lat_ms)
        except Exception as exc:
            err = str(exc)

        ok = (err is None and pred_mp == expected_mp)
        by_subcat.setdefault(subcat, []).append(ok)
        if err is None:
            if expected_mp and pred_mp:
                tp += 1
            elif (not expected_mp) and (not pred_mp):
                tn += 1
            elif (not expected_mp) and pred_mp:
                fp += 1
            else:
                fn += 1

        records.append({
            "id": item["id"],
            "category": item.get("category"),
            "subcategory": subcat,
            "question": q,
            "expected_multi_part": expected_mp,
            "pred": {"is_multi_part": pred_mp, "sub_queries": [q] if pred_mp is False else []},
            "match": ok,
            "error": err,
            "latency_ms": round(lat_ms, 1),
        })

    valid = [r for r in records if not r.get("error")]
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    summary = {
        "label": label,
        "lora_scale": lora_scale,
        "total": len(records),
        "valid": len(valid),
        "binary_routing_acc": f"{tp + tn}/{len(valid)}",
        "binary_routing_pct": round(100.0 * (tp + tn) / len(valid), 2) if valid else 0.0,
        "single_part_acc": f"{tn}/{tn + fp}",
        "multi_part_acc": f"{tp}/{tp + fn}",
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "multi_precision": round(prec, 4),
        "multi_recall": round(rec, 4),
        "multi_f1": round(f1, 4),
        "by_subcategory": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_subcat.items())},
        "latency_ms_mean": round(statistics.mean(lats), 1) if lats else 0.0,
        "latency_ms_median": round(statistics.median(lats), 1) if lats else 0.0,
        "errors": [
            {
                "id": r["id"],
                "subcategory": r["subcategory"],
                "expected": r["expected_multi_part"],
                "predicted": r["pred"]["is_multi_part"],
                "question": r["question"],
            }
            for r in records
            if not r["match"]
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "records": records}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def load_eval40() -> List[Dict[str, Any]]:
    d30 = json.loads((RAG_ROOT / "evaluation" / "datasets" / "golden_dataset_30_v3.json").read_text(encoding="utf-8"))
    d100 = json.loads((RAG_ROOT / "evaluation" / "datasets" / "golden_dataset_100.json").read_text(encoding="utf-8"))
    seen = {x["id"] for x in d30}
    items = list(d30)
    for x in d100:
        if x.get("subcategory") == "cross_doc_multi_hop" and x["id"] not in seen:
            items.append(x)
            seen.add(x["id"])
    return items


def load_eval100() -> List[Dict[str, Any]]:
    return json.loads((RAG_ROOT / "evaluation" / "datasets" / "golden_dataset_100.json").read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scripts-dir", type=Path, default=None, help="Directory containing validate_two_adapter_data.py")
    parser.add_argument("--offline-audit", nargs="*", type=Path, help="Re-score existing eval40 JSON files")
    parser.add_argument("--llama-server", type=str, help="Base URL of llama-server (e.g. http://127.0.0.1:8081)")
    parser.add_argument("--router-only", action="store_true", help="Evaluate Adapter 1 (Router) alone")
    parser.add_argument("--lora-scale", type=float, default=1.0, help="LoRA scale for --router-only (0.0=base, 1.0=LoRA)")
    parser.add_argument("--splitter-scale", type=float, default=1.0, help="Splitter LoRA scale in two-stage mode (0.0=base 3B splitter, 1.0=Splitter LoRA)")
    parser.add_argument("--eval-set", choices=["eval40", "eval100"], default="eval40")
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--router-lora-id", type=int, default=0)
    parser.add_argument("--splitter-lora-id", type=int, default=1)
    parser.add_argument("--out", type=Path, default=RAG_ROOT / "legacy_outputs" / "lora_eval_diagnostics" / "strict_two_stage_40.json")
    args = parser.parse_args()

    if args.offline_audit:
        for p in args.offline_audit:
            data = json.loads(p.read_text(encoding="utf-8"))
            recs = []
            for r in data["records"]:
                r_copy = dict(r)
                r_copy["strict"] = score_strict(r, r["pred"])
                recs.append(r_copy)
            s = summarize_records(p.stem, recs)
            print(json.dumps(s, indent=2, ensure_ascii=False))

    if args.llama_server:
        items = load_eval100() if args.eval_set == "eval100" else load_eval40()
        if args.router_only:
            lbl = args.label or f"router_{args.eval_set}_scale{args.lora_scale}"
            eval_router_only_llama_server(
                args.llama_server,
                args.router_lora_id,
                args.lora_scale,
                items,
                args.out,
                label=lbl,
            )
        else:
            eval_two_stage_llama_server(
                args.llama_server,
                args.router_lora_id,
                args.splitter_lora_id,
                items,
                args.out,
                label=args.label or "two_stage_llama_server",
                splitter_scale=args.splitter_scale,
            )


if __name__ == "__main__":
    main()
