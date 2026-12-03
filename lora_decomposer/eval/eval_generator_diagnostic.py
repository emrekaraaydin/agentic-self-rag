"""Controlled Faz 2B Generator Diagnostic over golden_dataset_30_v3.json (n=30).

Freezes identical v4-B retrieved contexts (rag_documents_v4 hybrid + auto-catalog +
header FlashRank using Two-Stage Multi-LoRA Decomposer v2 plans), then compares
one or more generator models apples-to-apples on:
  - Generation latency (mean / median ms)
  - ModernBERT-large-nli factual verification (entailment, contradiction, grounded rate)
  - Refusal & missing-context claim triggers
  - Full saved answers paired with ground truth for manual line-by-line audit.

Supports both Ollama models (default: qwen2.5:3b-instruct vs qwen2.5:7b-instruct)
and llama-server endpoints (with optional per-request LoRA id & scale) so future
generator-v1 LoRA adapters can be benchmarked on the exact same frozen contexts.
"""

from __future__ import annotations

import os

os.environ["ORT_DISABLE_TELEMETRY"] = "1"

import argparse
import asyncio
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import settings
from eval_retrieval_ablation import _load_decomposer_plans
from src.nodes import retrieve_node as ret_mod
from src.nodes.grade_hallucination_node import (
    _detect_clean_refusal,
    _detect_missing_context_claim,
    _evaluate_with_nli,
)
from src.nodes.grade_retrieval_node import grade_retrieval_node
from src.nodes.retrieve_node import retrieve_node
from src.prompts.system_prompts import GENERATOR_SYSTEM_PROMPT

DATASET_PATH = ROOT / "evaluation" / "datasets" / "golden_dataset_30_v3.json"
DIAG_DIR = ROOT / "legacy_outputs" / "lora_eval_diagnostics"
TWO_STAGE_CACHE = DIAG_DIR / "strict_two_stage_40.json"
FROZEN_CONTEXTS_PATH = DIAG_DIR / "v4b_frozen_contexts_30.json"
DEFAULT_OUT_PATH = DIAG_DIR / "generator_diag_v4b_30.json"

FALLBACK_MSG_NO_DOCS = (
    "I could not find any relevant documents in the knowledge base to answer your question."
)


def _format_context(documents: List[Document]) -> str:
    """Exact context formatter matching src/nodes/generate_node.py."""
    return "\n\n---\n\n".join(
        f"Document [{idx + 1}] (Source: {doc.metadata.get('source', 'unknown')}):\n{doc.page_content}"
        for idx, doc in enumerate(documents)
    )


def _serialize_doc(doc: Document) -> Dict[str, Any]:
    return {
        "page_content": doc.page_content,
        "metadata": dict(doc.metadata or {}),
    }


def _deserialize_docs(raw_docs: List[Dict[str, Any]]) -> List[Document]:
    return [
        Document(page_content=d["page_content"], metadata=d.get("metadata") or {})
        for d in raw_docs
    ]


async def build_or_load_frozen_contexts(
    dataset: List[Dict[str, Any]],
    cache_path: Path,
    reuse: bool = False,
) -> List[Dict[str, Any]]:
    """Retrieve and freeze v4-B contexts once so every generator arm sees identical evidence."""
    if reuse and cache_path.exists():
        print(f">>> Reusing frozen v4-B contexts from {cache_path}")
        return json.loads(cache_path.read_text(encoding="utf-8"))

    plans = _load_decomposer_plans(TWO_STAGE_CACHE, max_sq=6)

    settings.QDRANT_COLLECTION_NAME = "rag_documents_v4"  # type: ignore[misc]
    settings.RETRIEVAL_MODE = "hybrid"  # type: ignore[misc]
    settings.SOURCE_FILTER_ENABLED = True  # type: ignore[misc]
    settings.FLASHRANK_INCLUDE_HEADER = True  # type: ignore[misc]
    ret_mod._HYBRID_CAPABILITY_CACHE.clear()

    from src.indexing.vector_store import get_vector_store
    get_vector_store.cache_clear()

    frozen: List[Dict[str, Any]] = []
    t_start = time.perf_counter()
    for idx, item in enumerate(dataset, start=1):
        qid = item["id"]
        q = item["question"]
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

        docs: List[Document] = grade_out.get("documents") or []
        sources: List[Dict[str, Any]] = grade_out.get("sources") or []
        is_relevant: bool = bool(grade_out.get("is_relevant"))
        formatted_ctx = _format_context(docs) if docs else ""

        frozen.append(
            {
                "id": qid,
                "category": item.get("category", ""),
                "subcategory": item.get("subcategory", ""),
                "question": q,
                "ground_truth": item.get("ground_truth", ""),
                "target_doc": item.get("target_doc", ""),
                "source_reference": item.get("source_reference", ""),
                "is_multi_part": is_mp,
                "sub_queries": sqs,
                "is_relevant": is_relevant,
                "retrieval_ms": dt_ms,
                "doc_count": len(docs),
                "context_chars": len(formatted_ctx),
                "sources": sources,
                "documents": [_serialize_doc(d) for d in docs],
            }
        )
        print(
            f"  [Retrieve {idx:02d}/{len(dataset)}] {qid:12s} | rel={str(is_relevant):5s} | "
            f"docs={len(docs)} | chars={len(formatted_ctx):5d} | {dt_ms:6.1f} ms"
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(frozen, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f">>> Froze {len(frozen)} v4-B contexts in {time.perf_counter() - t_start:.1f}s -> {cache_path}")
    return frozen


def _call_llama_server_sync(
    server_url: str,
    model_alias: str,
    context: str,
    question: str,
    lora_entries: Optional[List[Dict[str, Any]]] = None,
    max_tokens: int = 1024,
) -> str:
    endpoint = f"{server_url.rstrip('/')}/v1/chat/completions"
    user_msg = f"Context:\n{context}\n\nQuestion: {question}\n\n"
    payload: Dict[str, Any] = {
        "model": model_alias,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": GENERATOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    }
    if lora_entries is not None:
        payload["lora"] = lora_entries

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return (data["choices"][0]["message"]["content"] or "").strip()


async def run_ollama_arm(
    arm_label: str,
    model_name: str,
    frozen_items: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Run generation on all active items using ChatOllama with production prompt & num_ctx=16384."""
    print(f"\n>>> Running Ollama generator arm [{arm_label}] model={model_name} ...")
    llm = ChatOllama(
        model=model_name,
        base_url=settings.OLLAMA_BASE_URL,
        temperature=0.0,
        num_ctx=settings.LLM_NUM_CTX,
        client_kwargs={"timeout": 180.0},
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", GENERATOR_SYSTEM_PROMPT),
            ("human", "Context:\n{context}\n\nQuestion: {question}\n\n{retry_notes}"),
        ]
    )
    chain = prompt | llm | StrOutputParser()

    # Warm-up call so cold model load does not pollute Q1 latency
    t_warm = time.perf_counter()
    await chain.ainvoke(
        {
            "context": "Document [1] (Source: warmup.pdf):\nGDPR Article 33 requires notification within 72 hours.",
            "question": "How many hours under GDPR Article 33?",
            "retry_notes": "",
        }
    )
    print(f"    Warm-up completed in {time.perf_counter() - t_warm:.2f}s")

    outputs: List[Dict[str, Any]] = []
    for idx, item in enumerate(frozen_items, start=1):
        qid = item["id"]
        if not item["is_relevant"] or item["doc_count"] == 0:
            outputs.append(
                {
                    "id": qid,
                    "skipped_by_retrieval_gate": True,
                    "generation": FALLBACK_MSG_NO_DOCS,
                    "gen_latency_ms": 0.0,
                }
            )
            print(f"  [{arm_label} {idx:02d}/{len(frozen_items)}] {qid:12s} | SKIPPED (retrieval gate -> fallback)")
            continue

        docs = _deserialize_docs(item["documents"])
        formatted_ctx = _format_context(docs)

        t0 = time.perf_counter()
        gen = (
            await chain.ainvoke(
                {"context": formatted_ctx, "question": item["question"], "retry_notes": ""}
            )
        ).strip()
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        outputs.append(
            {
                "id": qid,
                "skipped_by_retrieval_gate": False,
                "generation": gen,
                "gen_latency_ms": dt_ms,
                "gen_chars": len(gen),
            }
        )
        preview = gen.replace("\n", " ")[:90]
        print(f"  [{arm_label} {idx:02d}/{len(frozen_items)}] {qid:12s} | {dt_ms:7.1f} ms | len={len(gen):4d} | {preview}")

    return outputs


async def run_llama_server_arm(
    arm_label: str,
    server_url: str,
    model_alias: str,
    lora_entries: Optional[List[Dict[str, Any]]],
    frozen_items: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Run generation on llama-server (with optional LoRA selector) over frozen v4-B contexts."""
    print(f"\n>>> Running llama-server generator arm [{arm_label}] lora={lora_entries} ...")
    t_warm = time.perf_counter()
    await asyncio.to_thread(
        _call_llama_server_sync,
        server_url,
        model_alias,
        "Document [1] (Source: warmup.pdf):\nGDPR Article 33 requires notification within 72 hours.",
        "How many hours under GDPR Article 33?",
        lora_entries,
        64,
    )
    print(f"    Warm-up completed in {time.perf_counter() - t_warm:.2f}s")

    outputs: List[Dict[str, Any]] = []
    for idx, item in enumerate(frozen_items, start=1):
        qid = item["id"]
        if not item["is_relevant"] or item["doc_count"] == 0:
            outputs.append(
                {
                    "id": qid,
                    "skipped_by_retrieval_gate": True,
                    "generation": FALLBACK_MSG_NO_DOCS,
                    "gen_latency_ms": 0.0,
                }
            )
            print(f"  [{arm_label} {idx:02d}/{len(frozen_items)}] {qid:12s} | SKIPPED (retrieval gate -> fallback)")
            continue

        docs = _deserialize_docs(item["documents"])
        formatted_ctx = _format_context(docs)

        t0 = time.perf_counter()
        gen = await asyncio.to_thread(
            _call_llama_server_sync,
            server_url,
            model_alias,
            formatted_ctx,
            item["question"],
            lora_entries,
            1024,
        )
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        outputs.append(
            {
                "id": qid,
                "skipped_by_retrieval_gate": False,
                "generation": gen,
                "gen_latency_ms": dt_ms,
                "gen_chars": len(gen),
            }
        )
        preview = gen.replace("\n", " ")[:90]
        print(f"  [{arm_label} {idx:02d}/{len(frozen_items)}] {qid:12s} | {dt_ms:7.1f} ms | len={len(gen):4d} | {preview}")

    return outputs


def score_arm_with_nli(
    arm_label: str,
    frozen_items: List[Dict[str, Any]],
    gen_outputs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Score all generated answers with ModernBERT-large-nli after generation finishes (no GPU contention)."""
    print(f"\n>>> Scoring [{arm_label}] with ModernBERT-large-nli ...")
    by_id = {g["id"]: g for g in gen_outputs}
    records: List[Dict[str, Any]] = []

    for item in frozen_items:
        qid = item["id"]
        g = by_id[qid]
        gen = g["generation"]
        docs = _deserialize_docs(item["documents"])
        skipped = g["skipped_by_retrieval_gate"]

        if skipped:
            nli_info = {
                "verdict": "retrieval_fallback",
                "is_refusal": True,
                "clean_refusal_heuristic": True,
                "missing_context_claim": False,
                "would_trigger_reflection": False,
                "nli_entailment": 1.0,
                "nli_neutral": 0.0,
                "nli_contradiction": 0.0,
                "window_count": 0,
                "total_tokens": 0,
                "nli_ms": 0.0,
            }
        else:
            t0 = time.perf_counter()
            grade, _score, meta = _evaluate_with_nli(docs, gen, item["question"])
            nli_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            missing_claim = _detect_missing_context_claim(gen)
            would_reflect = missing_claim and bool(item["is_multi_part"]) and len(docs) > 0
            nli_info = {
                "verdict": grade.verdict,
                "is_refusal": bool(grade.is_refusal),
                "clean_refusal_heuristic": _detect_clean_refusal(gen),
                "missing_context_claim": missing_claim,
                "would_trigger_reflection": would_reflect,
                "nli_entailment": meta["nli_entailment"],
                "nli_neutral": meta["nli_neutral"],
                "nli_contradiction": meta["nli_contradiction"],
                "window_count": meta["window_count"],
                "total_tokens": meta["total_tokens"],
                "nli_ms": nli_ms,
            }

        records.append(
            {
                "id": qid,
                "category": item["category"],
                "subcategory": item["subcategory"],
                "is_multi_part": item["is_multi_part"],
                "question": item["question"],
                "ground_truth": item["ground_truth"],
                "source_reference": item["source_reference"],
                "doc_count": item["doc_count"],
                "context_chars": item["context_chars"],
                "skipped_by_retrieval_gate": skipped,
                "gen_latency_ms": g["gen_latency_ms"],
                "gen_chars": len(gen),
                "generation": gen,
                "nli": nli_info,
            }
        )

    active = [r for r in records if not r["skipped_by_retrieval_gate"]]
    in_scope = [r for r in active if r["category"] != "fallback"]
    in_dom_unans = [r for r in active if r["subcategory"] == "in_domain_unanswerable"]
    false_prem = [r for r in in_scope if r["subcategory"] == "false_premise"]

    grounded_in_scope = sum(1 for r in in_scope if r["nli"]["verdict"] == "grounded")
    halluc_in_scope = [r["id"] for r in in_scope if r["nli"]["verdict"] == "hallucinated"]
    false_refusals = [r["id"] for r in in_scope if r["nli"]["is_refusal"]]
    unans_refused = [r["id"] for r in in_dom_unans if r["nli"]["is_refusal"] or r["nli"]["missing_context_claim"]]
    reflect_triggers = [r["id"] for r in in_scope if r["nli"]["would_trigger_reflection"]]
    latencies = [r["gen_latency_ms"] for r in active]

    by_subcat: Dict[str, Dict[str, Any]] = {}
    for sc in sorted({r["subcategory"] for r in active}):
        rows = [r for r in active if r["subcategory"] == sc]
        by_subcat[sc] = {
            "n": len(rows),
            "nli_grounded": sum(1 for r in rows if r["nli"]["verdict"] == "grounded"),
            "nli_hallucinated": sum(1 for r in rows if r["nli"]["verdict"] == "hallucinated"),
            "refusals": sum(1 for r in rows if r["nli"]["is_refusal"]),
            "missing_claim": sum(1 for r in rows if r["nli"]["missing_context_claim"]),
            "mean_entail": round(statistics.mean(r["nli"]["nli_entailment"] for r in rows), 4),
            "mean_contra": round(statistics.mean(r["nli"]["nli_contradiction"] for r in rows), 4),
            "mean_gen_ms": round(statistics.mean(r["gen_latency_ms"] for r in rows), 1),
            "mean_chars": round(statistics.mean(r["gen_chars"] for r in rows), 1),
        }

    summary = {
        "arm": arm_label,
        "total_questions": len(records),
        "active_generated": len(active),
        "ood_skipped_by_retrieval_gate": len(records) - len(active),
        "in_scope_n": len(in_scope),
        "in_scope_nli_grounded": f"{grounded_in_scope}/{len(in_scope)}",
        "in_scope_nli_grounded_pct": round(grounded_in_scope / len(in_scope) * 100, 2),
        "in_scope_nli_hallucinated_ids": halluc_in_scope,
        "in_scope_false_refusal_ids": false_refusals,
        "in_scope_reflection_trigger_ids": reflect_triggers,
        "in_domain_unanswerable_refused": f"{len(unans_refused)}/{len(in_dom_unans)}",
        "in_domain_unanswerable_refused_ids": unans_refused,
        "false_premise_n": len(false_prem),
        "mean_entailment_in_scope": round(statistics.mean(r["nli"]["nli_entailment"] for r in in_scope), 4),
        "mean_contradiction_in_scope": round(statistics.mean(r["nli"]["nli_contradiction"] for r in in_scope), 4),
        "mean_gen_latency_ms": round(statistics.mean(latencies), 1),
        "median_gen_latency_ms": round(statistics.median(latencies), 1),
        "mean_gen_chars": round(statistics.mean(r["gen_chars"] for r in active), 1),
        "by_subcategory": by_subcat,
    }
    return {"summary": summary, "records": records}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Faz 2B Generator Diagnostic over frozen v4-B contexts")
    p.add_argument("--reuse-contexts", action="store_true", help="Reuse cached frozen contexts JSON")
    p.add_argument("--contexts-path", type=Path, default=FROZEN_CONTEXTS_PATH, help="Path to frozen contexts JSON")
    p.add_argument(
        "--ollama-models",
        nargs="*",
        default=["qwen2.5:3b-instruct", "qwen2.5:7b-instruct"],
        help="Ollama generator models to benchmark",
    )
    p.add_argument("--llama-server-url", type=str, default=None, help="Optional llama-server URL to also evaluate")
    p.add_argument("--llama-label", type=str, default="llama_3b", help="Label for llama-server arm")
    p.add_argument("--llama-lora-json", type=str, default=None, help="Optional JSON list for llama-server lora field")
    p.add_argument("--output", type=Path, default=DEFAULT_OUT_PATH, help="Output JSON path")
    return p.parse_args()


async def main() -> None:
    args = _parse_args()
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    frozen = await build_or_load_frozen_contexts(dataset, args.contexts_path, reuse=args.reuse_contexts)

    raw_arms: List[Tuple[str, List[Dict[str, Any]]]] = []
    for model in args.ollama_models:
        label = model.replace(":", "_").replace("/", "_")
        outs = await run_ollama_arm(label, model, frozen)
        raw_arms.append((label, outs))

    if args.llama_server_url:
        lora_entries = json.loads(args.llama_lora_json) if args.llama_lora_json else None
        outs = await run_llama_server_arm(
            args.llama_label,
            args.llama_server_url,
            settings.LLAMA_SERVER_MODEL,
            lora_entries,
            frozen,
        )
        raw_arms.append((args.llama_label, outs))

    results: Dict[str, Any] = {}
    for label, outs in raw_arms:
        res = score_arm_with_nli(label, frozen, outs)
        results[label] = res
        s = res["summary"]
        print(f"\n================ {label} ================")
        print(
            f"In-scope NLI Grounded : {s['in_scope_nli_grounded']} ({s['in_scope_nli_grounded_pct']}%) | "
            f"Hallucinated: {s['in_scope_nli_hallucinated_ids']}"
        )
        print(
            f"False Refusals        : {s['in_scope_false_refusal_ids']} | "
            f"Reflect Triggers: {s['in_scope_reflection_trigger_ids']}"
        )
        print(
            f"In-Domain Unans Refus.: {s['in_domain_unanswerable_refused']} {s['in_domain_unanswerable_refused_ids']}"
        )
        print(
            f"Entail / Contra (mean): {s['mean_entailment_in_scope']} / {s['mean_contradiction_in_scope']}"
        )
        print(
            f"Gen Latency mean/med  : {s['mean_gen_latency_ms']} ms / {s['median_gen_latency_ms']} ms | "
            f"Avg chars: {s['mean_gen_chars']}"
        )
        for sc, sc_m in s["by_subcategory"].items():
            print(
                f"  - {sc:24s}: grounded={sc_m['nli_grounded']}/{sc_m['n']} "
                f"refus={sc_m['refusals']} miss={sc_m['missing_claim']} "
                f"ent={sc_m['mean_entail']:.3f} con={sc_m['mean_contra']:.3f} "
                f"ms={sc_m['mean_gen_ms']} chars={sc_m['mean_chars']}"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full diagnostic traces to: {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
