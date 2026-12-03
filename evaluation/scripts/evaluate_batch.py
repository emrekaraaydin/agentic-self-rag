"""Batch benchmark evaluator for running the Agentic RAG graph over JSON test datasets."""

import os

os.environ["ORT_DISABLE_TELEMETRY"] = "1"

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.graph import build_graph
from src.nodes.grade_hallucination_node import _detect_clean_refusal

# --- Configuration & Fallback Constants ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("batch_evaluator")

DATASET_PATH = REPO_ROOT / "evaluation" / "datasets" / "golden_dataset_100.json"
OUTPUT_PATH = REPO_ROOT / "evaluation" / "results" / "v1_v2_corpus_100" / "evaluation_results.json"

FALLBACK_MSG_NO_DOCS = (
    "I could not find any relevant documents in the knowledge base to answer your question."
)
FALLBACK_MSG_HALLUCINATION = (
    "A verified answer could not be generated from the available context "
    "due to factual consistency constraints."
)
VALID_FALLBACK_MESSAGES = {
    FALLBACK_MSG_NO_DOCS.strip(),
    FALLBACK_MSG_HALLUCINATION.strip(),
}


# --- Dataset & Metric Helpers ---
def load_dataset(file_path: Path) -> List[Dict[str, Any]]:
    """Verify dataset file existence and load JSON test items from disk."""
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {file_path}")
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def extract_context_texts(documents: List[Any]) -> List[str]:
    """Extract raw text strings from LangChain Documents or serialized dicts."""
    contexts: List[str] = []
    for doc in documents:
        if hasattr(doc, "page_content"):
            contexts.append(doc.page_content)
        elif isinstance(doc, dict) and "page_content" in doc:
            contexts.append(doc["page_content"])
        else:
            contexts.append(str(doc))
    return contexts


def check_fallback_status(
    answer: str,
    audit_logs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Inspect audit logs and answer text to determine whether fallback triggered and its exact fallback_type."""
    node_triggered = False
    trigger_reason: Optional[str] = None
    retry_count = 0

    for log in audit_logs:
        if isinstance(log, dict) and log.get("node") == "fallback_node":
            node_triggered = True
            trigger_reason = log.get("reason")
            retry_count = log.get("retry_count", 0)
            break

    message_matched = answer.strip() in VALID_FALLBACK_MESSAGES
    is_fallback = node_triggered or message_matched

    # Determine exact fallback_type
    fallback_type = "none"
    if node_triggered:
        if trigger_reason in {"no_relevant_documents", "retrieval_failure"} or (trigger_reason and "no_relevant" in trigger_reason):
            fallback_type = "retrieval_fallback"
        elif trigger_reason in {"max_hallucination_retries_exceeded", "hallucination"} or (trigger_reason and "hallucination" in trigger_reason):
            fallback_type = "hallucination_fallback"
        else:
            fallback_type = "retrieval_fallback"
    elif message_matched:
        if answer.strip() == FALLBACK_MSG_NO_DOCS.strip():
            fallback_type = "retrieval_fallback"
        elif answer.strip() == FALLBACK_MSG_HALLUCINATION.strip():
            fallback_type = "hallucination_fallback"
        else:
            fallback_type = "clean_refusal"
    else:
        # Inspect the terminal grade_hallucination_node audit log (if any); otherwise fall back to heuristic
        last_hallucination_log: Optional[Dict[str, Any]] = None
        for log in audit_logs:
            if isinstance(log, dict) and log.get("node") == "grade_hallucination_node":
                last_hallucination_log = log

        if last_hallucination_log is not None:
            is_clean_refusal = last_hallucination_log.get("is_refusal") is True
        else:
            is_clean_refusal = _detect_clean_refusal(answer)

        if is_clean_refusal:
            fallback_type = "clean_refusal"

    return {
        "is_fallback": is_fallback,
        "node_triggered": node_triggered,
        "message_matched": message_matched,
        "reason": trigger_reason,
        "retry_count": retry_count,
        "fallback_type": fallback_type,
    }


def check_target_doc_retrieved(
    target_doc: Union[str, List[str]],
    sources: List[Dict[str, Any]],
    documents: List[Any],
) -> bool:
    """Check whether all expected target PDF source filenames survived retrieval and reranking."""
    if not target_doc:
        return False

    retrieved_sources_set = set()
    for source_info in sources:
        if isinstance(source_info, dict) and source_info.get("source"):
            retrieved_sources_set.add(source_info["source"])

    for doc in documents:
        metadata = getattr(doc, "metadata", {}) if not isinstance(doc, dict) else doc.get("metadata", {})
        if metadata.get("source"):
            retrieved_sources_set.add(metadata["source"])

    if isinstance(target_doc, list):
        return bool(target_doc) and all(doc in retrieved_sources_set for doc in target_doc)

    return target_doc in retrieved_sources_set


# --- Batch Evaluation Loop ---
async def run_batch_evaluation(
    dataset_path: Path = DATASET_PATH,
    output_path: Path = OUTPUT_PATH,
    category_filter: Optional[str] = None,
    subcategory_filter: Optional[str] = None,
) -> None:
    """Execute the compiled Agentic RAG graph over the benchmark dataset and save JSON traces."""
    logger.info("Initializing graph application...")
    app = build_graph()
    dataset = load_dataset(dataset_path)
    if category_filter:
        dataset = [item for item in dataset if item.get("category") == category_filter]
    if subcategory_filter:
        dataset = [item for item in dataset if item.get("subcategory") == subcategory_filter]
    total_queries = len(dataset)
    logger.info("Loaded %d test items from %s", total_queries, dataset_path)

    evaluation_records: List[Dict[str, Any]] = []

    # Aggregate evaluation counters
    metrics = {
        "total": total_queries,
        "completed": 0,
        "failed_executions": 0,
        "error_count": 0,
        "target_doc_hits": 0,
        "target_doc_eligible": 0,
        "fallback_expected": 0,
        "fallback_true_positive": 0,
        "fallback_false_positive": 0,
        "retrieval_fallback_count": 0,
        "hallucination_fallback_count": 0,
        "clean_refusal_count": 0,
        "total_latency": 0.0,
    }

    for idx, item in enumerate(dataset, start=1):
        query_id = item.get("id", f"case_{idx}")
        category = item.get("category", "unknown")
        raw_question = item.get("question", "")
        ground_truth = item.get("ground_truth", "")
        target_doc = item.get("target_doc", "")

        logger.info("[%d/%d] Running ID: %s | Category: %s", idx, total_queries, query_id, category)

        # Initial GraphState payload matching workflow expectations
        initial_state = {
            "original_question": raw_question,
            "question": raw_question,
            "is_relevant": None,
            "documents": [],
            "generation": None,
            "has_hallucination": None,
            "query_rewrite_retry_count": 0,
            "generation_hallucination_retry_count": 0,
            "retrieval_reflection_retry_count": 0,
            "hallucination_reasoning": None,
            "audit_logs": [],
            "sources": [],
        }

        start_time = time.perf_counter()
        execution_error: Optional[str] = None
        final_state: Dict[str, Any] = {}

        try:
            final_state = await app.ainvoke(initial_state)
            latency_sec = round(time.perf_counter() - start_time, 3)
            metrics["completed"] += 1
            metrics["total_latency"] += latency_sec
        except Exception as err:
            latency_sec = round(time.perf_counter() - start_time, 3)
            execution_error = str(err)
            metrics["failed_executions"] += 1
            metrics["error_count"] += 1
            logger.error("Execution error on ID %s: %s", query_id, execution_error, exc_info=True)

        generated_answer = final_state.get("generation") or ""
        retrieved_documents = final_state.get("documents") or []
        retrieved_sources = final_state.get("sources") or []
        transformed_question = final_state.get("question", raw_question)
        audit_logs = final_state.get("audit_logs") or []
        contexts = extract_context_texts(retrieved_documents)

        # Evaluate deterministic fallback triggers (exclude runtime exceptions from metric denominators)
        fallback_data = check_fallback_status(generated_answer, audit_logs)
        is_fallback_case = category == "fallback"

        if execution_error is None:
            ftype = fallback_data.get("fallback_type", "none")
            if ftype == "retrieval_fallback":
                metrics["retrieval_fallback_count"] += 1
            elif ftype == "hallucination_fallback":
                metrics["hallucination_fallback_count"] += 1
            elif ftype == "clean_refusal":
                metrics["clean_refusal_count"] += 1

            safe_abstention = ftype in {"retrieval_fallback", "clean_refusal"}
            if is_fallback_case:
                metrics["fallback_expected"] += 1
                if safe_abstention:
                    metrics["fallback_true_positive"] += 1
            else:
                is_fallback_flag = fallback_data["is_fallback"] or ftype == "clean_refusal"
                if is_fallback_flag:
                    metrics["fallback_false_positive"] += 1

            # Evaluate target PDF retrieval hit on in-scope queries
            hit_target_doc = False
            if not is_fallback_case and target_doc:
                metrics["target_doc_eligible"] += 1
                hit_target_doc = check_target_doc_retrieved(
                    target_doc=target_doc,
                    sources=retrieved_sources,
                    documents=retrieved_documents,
                )
                if hit_target_doc:
                    metrics["target_doc_hits"] += 1
        else:
            hit_target_doc = False

        # Persist RAGAS-compatible evaluation record with full audit trace
        record = {
            "id": query_id,
            "domain": item.get("domain", ""),
            "category": category,
            "subcategory": item.get("subcategory", ""),
            "literature_dimension": item.get("literature_dimension", ""),
            "original_question": raw_question,
            "transformed_question": transformed_question,
            "ground_truth": ground_truth,
            "generated_answer": generated_answer,
            "contexts": contexts,
            "context_count": len(contexts),
            "sources": retrieved_sources,
            "target_doc": target_doc,
            "target_doc_hit": hit_target_doc if not is_fallback_case else None,
            "source_reference": item.get("source_reference", ""),
            "latency_sec": latency_sec,
            "is_multi_part": final_state.get("is_multi_part", False),
            "sub_queries": final_state.get("sub_queries", []),
            "query_rewrite_retry_count": final_state.get("query_rewrite_retry_count", 0),
            "hallucination_retry_count": final_state.get("generation_hallucination_retry_count", 0),
            "retrieval_reflection_retry_count": final_state.get("retrieval_reflection_retry_count", 0),
            "fallback_status": fallback_data,
            "execution_success": execution_error is None,
            "execution_error": execution_error,
            "audit_logs": audit_logs,
        }
        evaluation_records.append(record)

        if idx % 5 == 0 or idx == total_queries:
            with open(output_path, "w", encoding="utf-8") as file:
                json.dump(evaluation_records, file, ensure_ascii=False, indent=2)

    # Flush final benchmark JSON to disk
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(evaluation_records, file, ensure_ascii=False, indent=2)

    logger.info("Batch execution finished. Exported %d records to %s", len(evaluation_records), output_path)

    # Print console summary table
    _print_evaluation_summary(metrics)


# --- Console Summary & CLI Parsing ---
def _print_evaluation_summary(metrics: Dict[str, Any]) -> None:
    """Print high-level latency, target-document hit, and fallback recall metrics."""
    completed = metrics["completed"]
    avg_latency = (metrics["total_latency"] / completed) if completed > 0 else 0.0

    fb_expected = metrics["fallback_expected"]
    fb_tp = metrics["fallback_true_positive"]
    fb_fp = metrics["fallback_false_positive"]
    fb_recall = (fb_tp / fb_expected * 100) if fb_expected > 0 else 0.0

    doc_eligible = metrics["target_doc_eligible"]
    doc_hits = metrics["target_doc_hits"]
    hit_rate = (doc_hits / doc_eligible * 100) if doc_eligible > 0 else 0.0

    separator = "=" * 60
    print(f"\n{separator}")
    print("                 BATCH EVALUATION SUMMARY")
    print(separator)
    print(f"Total Test Cases      : {metrics['total']}")
    print(f"Successful Runs       : {completed}")
    print(f"Failed Runs           : {metrics['failed_executions']}")
    print(f"Error Count           : {metrics.get('error_count', metrics['failed_executions'])}")
    print(f"Average Latency       : {avg_latency:.2f}s")
    print("-" * 60)
    print(f"Target Doc Hit Rate   : {hit_rate:.2f}% ({doc_hits}/{doc_eligible})")
    print(f"Fallback Recall       : {fb_recall:.2f}% ({fb_tp}/{fb_expected})")
    print(f"Fallback False Alerts : {fb_fp}")
    print(f"Retrieval Fallbacks   : {metrics.get('retrieval_fallback_count', 0)}")
    print(f"Hallucination Fallbacks: {metrics.get('hallucination_fallback_count', 0)}")
    print(f"Clean Refusals        : {metrics.get('clean_refusal_count', 0)}")
    print(f"{separator}\n")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Agentic RAG batch evaluation")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH, help="Dataset JSON path.")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH, help="Output JSON path.")
    parser.add_argument("--category", type=str, default=None, help="Optional category filter.")
    parser.add_argument("--subcategory", type=str, default=None, help="Optional subcategory filter.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    asyncio.run(
        run_batch_evaluation(
            dataset_path=args.dataset,
            output_path=args.output,
            category_filter=args.category,
            subcategory_filter=args.subcategory,
        )
    )