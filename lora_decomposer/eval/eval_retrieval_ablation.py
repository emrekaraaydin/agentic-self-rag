"""Controlled retrieval-only ablation benchmark over golden_dataset_30_v3.json (n=30).

Runs ONLY retrieve_node -> grade_retrieval_node across identical cached sub-queries
from crag-decomposer-3b-lora (and optionally qwen2.5:7b-instruct) so retrieval
configurations are compared strictly apples-to-apples in ~60 seconds.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import settings
from src.nodes import retrieve_node as ret_mod
from src.nodes.grade_retrieval_node import grade_retrieval_node
from src.nodes.retrieve_node import retrieve_node

DATASET_PATH = ROOT / "evaluation" / "datasets" / "golden_dataset_30_v3.json"
DIAG_DIR = ROOT / "legacy_outputs" / "lora_eval_diagnostics"
LORA_DECOMP_CACHE = DIAG_DIR / "lora40_crag-decomposer-3b-lora.json"
B7_DECOMP_CACHE = DIAG_DIR / "baseline40_qwen2.5_7b-instruct.json"
OUT_PATH = DIAG_DIR / "retrieval_ablation_v4_30.json"


def _load_decomposer_plans(cache_path: Path, max_sq: int = 6) -> Dict[str, Tuple[bool, List[str]]]:
    data = json.loads(cache_path.read_text(encoding="utf-8"))
    rows = data["records"] if isinstance(data, dict) and "records" in data else data
    plans: Dict[str, Tuple[bool, List[str]]] = {}
    for r in rows:
        qid = r["id"]
        pred = r.get("pred") or r
        is_mp = bool(pred.get("is_multi_part"))
        raw_sqs = [q.strip() for q in (pred.get("sub_queries") or []) if q and q.strip()]
        seen = set()
        sqs: List[str] = []
        for q in raw_sqs:
            low = q.lower()
            if low not in seen:
                seen.add(low)
                sqs.append(q)
            if len(sqs) >= max_sq:
                break
        if not is_mp or len(sqs) < 2:
            plans[qid] = (False, [r["question"].strip()])
        else:
            plans[qid] = (True, sqs)
    return plans


def _compute_purity(target_doc: Any, sources: List[Dict[str, Any]]) -> float:
    if not sources:
        return 0.0
    targets = set(target_doc) if isinstance(target_doc, list) else ({target_doc} if target_doc else set())
    if not targets:
        return 0.0
    hits = sum(1 for s in sources if s.get("source") in targets)
    return hits / len(sources)


def _compute_target_hit(target_doc: Any, sources: List[Dict[str, Any]]) -> bool:
    retrieved = {s.get("source") for s in sources if s.get("source")}
    if isinstance(target_doc, list):
        return bool(target_doc) and all(t in retrieved for t in target_doc)
    return bool(target_doc) and target_doc in retrieved


def _compute_balanced_xdoc(target_doc: Any, sources: List[Dict[str, Any]]) -> bool:
    if not isinstance(target_doc, list) or len(target_doc) < 2:
        return False
    counts: Dict[str, int] = defaultdict(int)
    for s in sources:
        src = s.get("source")
        if src:
            counts[src] += 1
    return all(counts[t] >= 2 for t in target_doc)


async def run_arm(
    arm_name: str,
    dataset: List[Dict[str, Any]],
    plans: Dict[str, Tuple[bool, List[str]]],
    collection_name: str,
    retrieval_mode: str,
    source_filter_enabled: bool,
    flashrank_include_header: bool,
) -> Dict[str, Any]:
    # Configure runtime flags cleanly
    settings.QDRANT_COLLECTION_NAME = collection_name  # type: ignore[misc]
    settings.RETRIEVAL_MODE = retrieval_mode  # type: ignore[misc]
    settings.SOURCE_FILTER_ENABLED = source_filter_enabled  # type: ignore[misc]
    settings.FLASHRANK_INCLUDE_HEADER = flashrank_include_header  # type: ignore[misc]
    ret_mod._HYBRID_CAPABILITY_CACHE.clear()

    # Ensure legacy dense vector_store uses the right collection if dense mode
    from src.indexing.vector_store import get_vector_store
    get_vector_store.cache_clear()

    records: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []

    for item in dataset:
        qid = item["id"]
        q = item["question"]
        category = item.get("category", "")
        subcat = item.get("subcategory", "")
        target_doc = item.get("target_doc")
        is_mp, sqs = plans.get(qid, (False, [q]))

        state: Dict[str, Any] = {
            "original_question": q,
            "question": q,
            "is_multi_part": is_mp,
            "sub_queries": sqs,
            "query_rewrite_retry_count": 0,
            "retained_documents": [],
            "documents": [],
            "sources": [],
            "audit_logs": [],
        }

        t0 = time.perf_counter()
        ret_out = await retrieve_node(state)
        state.update(ret_out)
        grade_out = await grade_retrieval_node(state)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        latencies_ms.append(dt_ms)

        sources = grade_out.get("sources") or []
        is_relevant = bool(grade_out.get("is_relevant"))
        top_score = max((float(s.get("rerank_score") or 0.0) for s in sources), default=0.0)
        is_fallback = category == "fallback"

        rec = {
            "id": qid,
            "category": category,
            "subcategory": subcat,
            "is_multi_part": is_mp,
            "sub_queries": sqs,
            "applied_source_filters": ret_out["audit_logs"][0].get("applied_source_filters", {}),
            "is_relevant": is_relevant,
            "passed_doc_count": len(sources),
            "top_rerank_score": round(top_score, 4),
            "target_doc": target_doc,
            "retrieved_sources": [s.get("source") for s in sources],
            "retrieved_pages": [s.get("page") for s in sources],
            "target_doc_hit": None if is_fallback else _compute_target_hit(target_doc, sources),
            "source_purity": None if is_fallback else round(_compute_purity(target_doc, sources), 4),
            "balanced_xdoc": _compute_balanced_xdoc(target_doc, sources) if subcat == "cross_doc_multi_hop" else None,
            "latency_ms": dt_ms,
        }
        records.append(rec)

    in_scope = [r for r in records if r["category"] != "fallback"]
    fallbacks = [r for r in records if r["category"] == "fallback"]
    xdocs = [r for r in in_scope if r["subcategory"] == "cross_doc_multi_hop"]

    hit_count = sum(1 for r in in_scope if r["target_doc_hit"])
    avg_purity = statistics.mean(r["source_purity"] for r in in_scope)
    avg_docs = statistics.mean(r["passed_doc_count"] for r in in_scope)
    in_scope_relevant = sum(1 for r in in_scope if r["is_relevant"])
    xdoc_balanced = sum(1 for r in xdocs if r["balanced_xdoc"])
    fb_rejected = sum(1 for r in fallbacks if not r["is_relevant"])

    by_subcat: Dict[str, Dict[str, Any]] = {}
    for sc in sorted({r["subcategory"] for r in in_scope}):
        sub_rows = [r for r in in_scope if r["subcategory"] == sc]
        by_subcat[sc] = {
            "n": len(sub_rows),
            "hit": sum(1 for r in sub_rows if r["target_doc_hit"]),
            "purity": round(statistics.mean(r["source_purity"] for r in sub_rows) * 100, 2),
        }

    summary = {
        "arm": arm_name,
        "collection": collection_name,
        "retrieval_mode": retrieval_mode,
        "source_filter_enabled": source_filter_enabled,
        "flashrank_include_header": flashrank_include_header,
        "in_scope_n": len(in_scope),
        "target_doc_hit": hit_count,
        "target_doc_hit_pct": round(hit_count / len(in_scope) * 100, 2),
        "context_source_purity_pct": round(avg_purity * 100, 2),
        "in_scope_relevant": in_scope_relevant,
        "avg_context_count": round(avg_docs, 2),
        "xdoc_balanced": f"{xdoc_balanced}/{len(xdocs)}",
        "fallback_retrieval_rejected": f"{fb_rejected}/{len(fallbacks)}",
        "fallback_details": [
            {
                "id": r["id"],
                "subcat": r["subcategory"],
                "is_relevant": r["is_relevant"],
                "docs": r["passed_doc_count"],
                "top_score": r["top_rerank_score"],
                "filters": r["applied_source_filters"],
            }
            for r in fallbacks
        ],
        "mean_latency_ms": round(statistics.mean(latencies_ms), 1),
        "median_latency_ms": round(statistics.median(latencies_ms), 1),
        "by_subcategory": by_subcat,
        "misses_or_impure": [
            {
                "id": r["id"],
                "subcat": r["subcategory"],
                "hit": r["target_doc_hit"],
                "purity": r["source_purity"],
                "target": r["target_doc"],
                "got": r["retrieved_sources"],
                "filters": r["applied_source_filters"],
            }
            for r in in_scope
            if (not r["target_doc_hit"]) or (r["source_purity"] < 1.0)
        ],
    }
    return {"summary": summary, "records": records}


async def main() -> None:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    lora_plans = _load_decomposer_plans(LORA_DECOMP_CACHE, max_sq=6)
    b7_plans = _load_decomposer_plans(B7_DECOMP_CACHE, max_sq=6)

    arms_config = [
        ("v2_baseline_lora3b", lora_plans, "rag_documents", "dense", False, False),
        ("v4a_hybrid_header_nofilter_lora3b", lora_plans, "rag_documents_v4", "hybrid", False, True),
        ("v4b_hybrid_catalog_lora3b", lora_plans, "rag_documents_v4", "hybrid", True, True),
        ("v4b_hybrid_catalog_7b_decomp", b7_plans, "rag_documents_v4", "hybrid", True, True),
    ]

    results = {}
    for name, plans, coll, mode, sf, hdr in arms_config:
        print(f"\n>>> Running arm: {name} (coll={coll}, mode={mode}, filter={sf}, hdr={hdr})...")
        res = await run_arm(name, dataset, plans, coll, mode, sf, hdr)
        results[name] = res
        s = res["summary"]
        print(
            f"    Hit: {s['target_doc_hit']}/{s['in_scope_n']} ({s['target_doc_hit_pct']}%) | "
            f"Purity: {s['context_source_purity_pct']}% | "
            f"xDoc Balanced: {s['xdoc_balanced']} | "
            f"OOD Rejected: {s['fallback_retrieval_rejected']} | "
            f"Mean: {s['mean_latency_ms']} ms"
        )
        print(f"    By subcat: {s['by_subcategory']}")
        if s["misses_or_impure"]:
            print(f"    Impure/Miss ({len(s['misses_or_impure'])}):")
            for m in s["misses_or_impure"]:
                print(f"      - {m['id']} ({m['subcat']}): hit={m['hit']} purity={m['purity']} filters={m['filters']} got={m['got']}")
        print(f"    Fallback details: {s['fallback_details']}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full ablation traces to: {OUT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
