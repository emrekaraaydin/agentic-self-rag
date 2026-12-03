"""Standalone node-level benchmark for decompose_query_node across Ollama models.

Evaluates JSON validity, latency, single-part vs multi-part accuracy,
statute/entity preservation, and zero-hallucination quality without altering
existing CRAG code.
"""
import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

RAG_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAG_ROOT))

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from config import settings
from src.chains.models import QueryPlan
from src.prompts.system_prompts import DECOMPOSER_SYSTEM_PROMPT

# Canonical statute aliases for automated coverage / hallucination audit
STATUTE_PATTERNS = {
    "gdpr": re.compile(r"\b(gdpr|2016/679|general data protection regulation)\b", re.I),
    "ai_act": re.compile(r"\b(ai act|2024/1689|artificial intelligence act)\b", re.I),
    "nis2": re.compile(r"\b(nis\s?2|2022/2555)\b", re.I),
    "kvkk": re.compile(r"\b(kvkk|6698|personal data protection board|turkish.*law)\b", re.I),
    "hipaa": re.compile(r"\b(hipaa|privacy rule|164\.\d+|160\.\d+)\b", re.I),
}

SINGLE_PART_SUBCATS = {
    "direct_factoid",
    "lexical_mismatch",
    "false_premise",
    "in_domain_unanswerable",
    "out_of_domain",
}
MULTI_PART_SUBCATS = {"cross_doc_multi_hop", "intra_doc_multi_hop"}


def detect_statutes(text: str) -> set:
    return {k for k, pat in STATUTE_PATTERNS.items() if pat.search(text or "")}


def score_prediction(item: Dict[str, Any], pred: Dict[str, Any]) -> Dict[str, Any]:
    q = item["question"]
    subcat = item.get("subcategory", "")
    is_mp = pred.get("is_multi_part")
    sqs = pred.get("sub_queries") or []
    q_statutes = detect_statutes(q)
    sq_text = " ".join(sqs)
    sq_statutes = detect_statutes(sq_text)

    # Expected multi-part for clear single-part vs cross_doc
    expected_mp = None
    if subcat in SINGLE_PART_SUBCATS:
        expected_mp = False
    elif subcat == "cross_doc_multi_hop":
        expected_mp = True

    mp_match = (is_mp == expected_mp) if expected_mp is not None else None
    missing_statutes = sorted(q_statutes - sq_statutes) if q_statutes else []
    hallucinated_statutes = sorted(sq_statutes - q_statutes)
    # Check duplicate sub-queries
    low_sqs = [s.strip().lower() for s in sqs if s and s.strip()]
    has_dup = len(low_sqs) != len(set(low_sqs))
    count_ok = (len(low_sqs) == 1) if not is_mp else (2 <= len(low_sqs) <= 3)

    # For cross_doc: each statute in question should appear in at least one sub-query,
    # AND sub-queries should actually separate statutes (not all dumped into 1 query only)
    xdoc_clean_split = None
    if subcat == "cross_doc_multi_hop":
        per_sq_sets = [detect_statutes(s) for s in sqs]
        all_covered = len(missing_statutes) == 0 and len(hallucinated_statutes) == 0
        focused = any(len(st) == 1 for st in per_sq_sets) and len(low_sqs) >= 2
        xdoc_clean_split = bool(is_mp and all_covered and focused and not has_dup)

    return {
        "expected_multi_part": expected_mp,
        "multi_part_match": mp_match,
        "missing_statutes": missing_statutes,
        "hallucinated_statutes": hallucinated_statutes,
        "has_duplicate_subqueries": has_dup,
        "count_ok": count_ok,
        "xdoc_clean_split": xdoc_clean_split,
    }


async def eval_model(model: str, num_ctx: int, items: List[Dict[str, Any]], out_path: Path) -> Dict[str, Any]:
    llm = ChatOllama(
        model=model,
        base_url=settings.OLLAMA_BASE_URL,
        temperature=0.0,
        num_ctx=num_ctx,
        client_kwargs={"timeout": settings.REQUEST_TIMEOUT},
    )
    structured_llm = llm.with_structured_output(QueryPlan)
    prompt = ChatPromptTemplate.from_messages([
        ("system", DECOMPOSER_SYSTEM_PROMPT),
        ("human", "User question:\n\n{question}"),
    ])
    chain = prompt | structured_llm

    # Warmup call so cold model load time doesn't skew query 1
    t_warm = time.perf_counter()
    try:
        await chain.ainvoke({"question": "What is Article 1 of GDPR?"})
    except Exception:
        pass
    warmup_sec = round(time.perf_counter() - t_warm, 3)

    records = []
    for item in items:
        t0 = time.perf_counter()
        err = None
        pred = {"is_multi_part": None, "sub_queries": []}
        try:
            plan: QueryPlan = await chain.ainvoke({"question": item["question"]})
            pred = {"is_multi_part": plan.is_multi_part, "sub_queries": plan.sub_queries}
        except Exception as e:
            err = str(e)
        lat_ms = round((time.perf_counter() - t0) * 1000, 1)
        scores = score_prediction(item, pred) if err is None else {"error": True}
        records.append({
            "id": item["id"],
            "category": item.get("category"),
            "subcategory": item.get("subcategory"),
            "question": item["question"],
            "pred": pred,
            "error": err,
            "latency_ms": lat_ms,
            "scores": scores,
        })

    # Aggregate summary
    valid = [r for r in records if r["error"] is None]
    lats = [r["latency_ms"] for r in records]
    single_items = [r for r in valid if r["subcategory"] in SINGLE_PART_SUBCATS]
    xdoc_items = [r for r in valid if r["subcategory"] == "cross_doc_multi_hop"]
    intra_items = [r for r in valid if r["subcategory"] == "intra_doc_multi_hop"]

    summary = {
        "model": model,
        "num_ctx": num_ctx,
        "warmup_sec": warmup_sec,
        "total": len(records),
        "json_valid": len(valid),
        "latency_ms_mean": round(statistics.mean(lats), 1) if lats else 0,
        "latency_ms_median": round(statistics.median(lats), 1) if lats else 0,
        "single_part_correct": sum(1 for r in single_items if r["scores"]["multi_part_match"] is True),
        "single_part_total": len(single_items),
        "xdoc_multi_part_true": sum(1 for r in xdoc_items if r["pred"]["is_multi_part"] is True),
        "xdoc_clean_split": sum(1 for r in xdoc_items if r["scores"]["xdoc_clean_split"] is True),
        "xdoc_total": len(xdoc_items),
        "intra_multi_part_true": sum(1 for r in intra_items if r["pred"]["is_multi_part"] is True),
        "intra_total": len(intra_items),
        "missing_statute_errors": sum(1 for r in valid if r["scores"]["missing_statutes"]),
        "hallucinated_statute_errors": sum(1 for r in valid if r["scores"]["hallucinated_statutes"]),
        "duplicate_subquery_errors": sum(1 for r in valid if r["scores"]["has_duplicate_subqueries"]),
        "count_rule_violations": sum(1 for r in valid if not r["scores"]["count_ok"]),
    }
    out_path.write_text(json.dumps({"summary": summary, "records": records}, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True, help="model:num_ctx pairs")
    parser.add_argument("--tag", default="eval40")
    args = parser.parse_args()

    # Build 40-query stratified eval set: all 30 from golden_dataset_30_v3 + remaining 10 xdoc from golden_dataset_100
    d30 = json.loads((RAG_ROOT / "evaluation" / "datasets" / "golden_dataset_30_v3.json").read_text(encoding="utf-8"))
    d100 = json.loads((RAG_ROOT / "evaluation" / "datasets" / "golden_dataset_100.json").read_text(encoding="utf-8"))
    seen = {x["id"] for x in d30}
    items = list(d30)
    for x in d100:
        if x.get("subcategory") == "cross_doc_multi_hop" and x["id"] not in seen:
            items.append(x)
            seen.add(x["id"])

    out_dir = RAG_ROOT / "legacy_outputs" / "lora_eval_diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_summaries = []
    for spec in args.models:
        if "::" in spec:
            m, ctx = spec.rsplit("::", 1)
            ctx = int(ctx)
        else:
            m, ctx = spec, 2048
        safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", m)
        s = await eval_model(m, ctx, items, out_dir / f"{args.tag}_{safe}.json")
        all_summaries.append(s)
        print(json.dumps(s, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
