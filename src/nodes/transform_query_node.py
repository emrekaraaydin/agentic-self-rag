"""SLM-based query rewriting node with post-processing for repetitive parenthetical expansions."""

import logging
import re
from typing import Any, Dict, List
from config import settings
from src.chains.factory import create_query_rewriter_chain
from src.state.state import GraphState

logger = logging.getLogger(__name__)


# --- Rewritten Query Cleanup ---
def _clean_rewritten_query(raw_query: str) -> str:
    """Clean SLM rewritten query output while preserving verbatim legal/technical parentheticals."""
    text = re.sub(r"\s+", " ", (raw_query or "")).strip()
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        text = text[1:-1].strip()

    text = re.sub(r"^(?:rewritten\s+query|simplified\s+query|query)\s*:\s*", "", text, flags=re.IGNORECASE).strip()

    meta_pattern = re.compile(r"\s*\((?:note|notes|rewritten|simplified|explanation|clarification|original|query)\b[^)]*\)\s*([?.!]?)$", re.IGNORECASE)
    match = meta_pattern.search(text)
    if match:
        term_punct = match.group(1)
        text = text[:match.start()].strip()
        if term_punct and not text.endswith(tuple("?.!")):
            text = f"{text}{term_punct}"

    return text


# --- Graph Node ---
async def transform_query_node(state: GraphState) -> Dict[str, Any]:
    """Rewrite a failing query with the SLM to recover after zero rerank hits."""
    logger.info("Executing async query transformation...")
    question: str = state.get("question", "")
    transformed_query: str = question
    retry_count: int = state.get("query_rewrite_retry_count", 0) + 1
    try:
        rewriter_chain = create_query_rewriter_chain()
        result = await rewriter_chain.ainvoke({"question": transformed_query})

        if result and result.strip():
            transformed_query = _clean_rewritten_query(result.strip())
            logger.info(
                "Query transformed from '%s' to '%s' (temperature: %.2f)",
                question,
                transformed_query,
                settings.SLM_MIN_TEMPERATURE,
            )
    except Exception as exc:
        logger.error("Query transformation failed: %s", exc, exc_info=True)

    log_entry: Dict[str, Any] = {
        "node": "transform_query_node",
        "original_query": question,
        "transformed_query": transformed_query,
        "temperature": settings.SLM_MIN_TEMPERATURE,
        "success": transformed_query != question,
    }

    return {
        "question": transformed_query,
        "sub_queries": [transformed_query],
        "query_rewrite_retry_count": retry_count,
        "audit_logs": [log_entry],
    }
