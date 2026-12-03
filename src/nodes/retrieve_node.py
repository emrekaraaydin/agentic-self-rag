"""Asynchronous hybrid (BM25 + dense RRF) and legacy dense retrieval node over Qdrant."""

import asyncio
import logging
from typing import Any, Dict, List, Optional, Set, Tuple

from langchain_core.documents import Document
from qdrant_client.http import models as rest_models
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from config import settings
from src.indexing.catalog import load_catalog, match_catalog_sources
from src.indexing.sparse import build_query_sparse_vector
from src.indexing.vector_store import (
    get_embedding_model,
    get_sync_qdrant_client,
    get_vector_store,
)
from src.state.state import GraphState

logger = logging.getLogger(__name__)

_HYBRID_CAPABILITY_CACHE: Dict[str, bool] = {}
_MIN_FILTERED_RESULTS = 5


# --- Collection Capability & Query Helpers ---
def _format_nomic_query(query: str) -> str:
    """Prepend the required asymmetric 'search_query:' prefix for nomic-embed-text."""
    cleaned_query = query.strip()
    if cleaned_query.startswith("search_query:"):
        return cleaned_query
    return f"search_query: {cleaned_query}"


def _collection_supports_hybrid(collection_name: str) -> bool:
    """Detect whether the target Qdrant collection has named 'dense' and 'sparse' vectors."""
    if settings.RETRIEVAL_MODE == "dense":
        return False
    if settings.RETRIEVAL_MODE == "hybrid":
        return True
    if collection_name in _HYBRID_CAPABILITY_CACHE:
        return _HYBRID_CAPABILITY_CACHE[collection_name]

    try:
        info = get_sync_qdrant_client().get_collection(collection_name=collection_name)
        params = info.config.params
        vectors = params.vectors
        sparse_vectors = params.sparse_vectors
        has_named_dense = isinstance(vectors, dict) and "dense" in vectors
        has_named_sparse = isinstance(sparse_vectors, dict) and "sparse" in sparse_vectors
        supported = bool(has_named_dense and has_named_sparse)
    except Exception as exc:
        logger.warning("Could not inspect Qdrant collection '%s' (%s); falling back to dense.", collection_name, exc)
        supported = False

    _HYBRID_CAPABILITY_CACHE[collection_name] = supported
    logger.info("Qdrant collection '%s' hybrid capability detected: %s", collection_name, supported)
    return supported


def _point_to_scored_document(point: Any) -> Tuple[Document, float]:
    """Convert a Qdrant ScoredPoint into a LangChain (Document, score) tuple."""
    payload = point.payload or {}
    text = str(payload.get("page_content") or "")
    meta = dict(payload.get("metadata") or {})
    for key in ("source", "page", "chunk_id", "doc_title"):
        if key not in meta and key in payload:
            meta[key] = payload[key]
    if "chunk_id" not in meta:
        meta["chunk_id"] = str(point.id)
    return Document(page_content=text, metadata=meta), float(point.score or 0.0)


def _run_hybrid_query_sync(
    collection_name: str,
    dense_vec: List[float],
    sparse_vec: rest_models.SparseVector,
    top_k: int,
    matched_sources: Optional[List[str]] = None,
) -> Tuple[List[Tuple[Document, float]], List[str]]:
    """Run Qdrant RRF fusion over dense + BM25 sparse prefetches with optional soft source filter."""
    client = get_sync_qdrant_client()
    prefetch_limit = max(top_k, top_k * max(1, settings.HYBRID_PREFETCH_MULTIPLIER))

    def _execute(q_filter: Optional[rest_models.Filter]) -> List[Tuple[Document, float]]:
        prefetches: List[rest_models.Prefetch] = [
            rest_models.Prefetch(
                query=dense_vec,
                using="dense",
                filter=q_filter,
                limit=prefetch_limit,
            )
        ]
        if sparse_vec.indices:
            prefetches.append(
                rest_models.Prefetch(
                    query=sparse_vec,
                    using="sparse",
                    filter=q_filter,
                    limit=prefetch_limit,
                )
            )
        resp = client.query_points(
            collection_name=collection_name,
            prefetch=prefetches,
            query=rest_models.FusionQuery(fusion=rest_models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )
        return [_point_to_scored_document(pt) for pt in resp.points]

    applied_filter: List[str] = []
    if matched_sources:
        q_filter = rest_models.Filter(
            must=[
                rest_models.FieldCondition(
                    key="source",
                    match=rest_models.MatchAny(any=matched_sources),
                )
            ]
        )
        filtered_hits = _execute(q_filter)
        if len(filtered_hits) >= _MIN_FILTERED_RESULTS:
            return filtered_hits, list(matched_sources)
        logger.info(
            "Filtered hybrid search returned only %d hit(s) for sources=%s; falling back to unfiltered hybrid.",
            len(filtered_hits),
            matched_sources,
        )

    return _execute(None), applied_filter


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=0.2, max=2.0),
    retry=retry_if_exception_type(Exception),
    before_sleep=before_sleep_log(logger, logging.WARNING),
)
async def _fetch_documents_with_retry(
    query: str,
    top_k: int,
) -> Tuple[List[Tuple[Document, float]], List[str]]:
    """Run hybrid BM25+dense RRF search (or legacy dense search) against Qdrant with retries."""
    collection_name = settings.QDRANT_COLLECTION_NAME
    if _collection_supports_hybrid(collection_name):
        formatted_query = _format_nomic_query(query)
        embedding_client = get_embedding_model()
        dense_vec = await embedding_client.aembed_query(formatted_query)
        sparse_vec = build_query_sparse_vector(query)

        matched_sources: List[str] = []
        if settings.SOURCE_FILTER_ENABLED:
            catalog = load_catalog(str(settings.CATALOG_PATH))
            matched_sources = match_catalog_sources(query, catalog)

        return await asyncio.to_thread(
            _run_hybrid_query_sync,
            collection_name,
            dense_vec,
            sparse_vec,
            top_k,
            matched_sources,
        )

    # Legacy dense-only collection fallback
    vector_store = get_vector_store()
    formatted_query = _format_nomic_query(query)
    scored = await vector_store.asimilarity_search_with_score(query=formatted_query, k=top_k)
    return scored, []


def _deduplicate_scored_docs(
    scored_docs: List[Tuple[Document, float]],
    limit: int,
    matched_sub_query: str = "",
) -> List[Document]:
    """Sort scored documents descending, deduplicate by chunk ID, and annotate metadata."""
    sorted_docs = sorted(scored_docs, key=lambda item: float(item[1]), reverse=True)
    seen_ids: Set[str] = set()
    unique_docs: List[Document] = []
    for doc, score in sorted_docs:
        chunk_id: str = (
            doc.metadata.get("chunk_id")
            or doc.metadata.get("id")
            or doc.page_content
        )
        if chunk_id not in seen_ids:
            seen_ids.add(chunk_id)
            doc_copy = Document(page_content=doc.page_content, metadata=dict(doc.metadata))
            doc_copy.metadata["retrieval_score"] = float(score)
            if matched_sub_query:
                doc_copy.metadata["matched_sub_query"] = matched_sub_query
            unique_docs.append(doc_copy)
        if len(unique_docs) >= limit:
            break
    return unique_docs


# --- Graph Node ---
async def retrieve_node(state: GraphState) -> Dict[str, Any]:
    """Concurrently retrieve candidate chunks for sub-queries or single/rewritten queries."""
    sub_queries: List[str] = [
        q.strip() for q in (state.get("sub_queries") or []) if q and q.strip()
    ]
    transformed_query: str = state.get("question", "").strip()
    original_query: str = state.get("original_question", "").strip()
    rewrite_retry_count: int = state.get("query_rewrite_retry_count", 0)
    is_reflective_pass: bool = bool(state.get("retained_documents"))
    top_k = settings.RETRIEVAL_TOP_K

    sub_query_documents: Dict[str, List[Document]] = {}
    applied_source_filters: Dict[str, List[str]] = {}

    # Multi-part or reflective multi-query retrieval branch
    if len(sub_queries) > 1:
        per_sq_k = max(25, top_k // len(sub_queries))
        logger.info(
            "Executing decomposed async retrieval for %d sub-queries (per_sq_k=%d): %s",
            len(sub_queries),
            per_sq_k,
            sub_queries,
        )
        nested_results = await asyncio.gather(
            *[_fetch_documents_with_retry(query=sq, top_k=per_sq_k) for sq in sub_queries]
        )

        merged_documents: List[Document] = []
        seen_union: Set[str] = set()
        for sq, (scored_docs, filt_sources) in zip(sub_queries, nested_results):
            if filt_sources:
                applied_source_filters[sq] = filt_sources
            sq_docs = _deduplicate_scored_docs(scored_docs, limit=per_sq_k, matched_sub_query=sq)
            sub_query_documents[sq] = sq_docs
            for doc in sq_docs:
                cid = doc.metadata.get("chunk_id") or doc.metadata.get("id") or doc.page_content
                if cid not in seen_union:
                    seen_union.add(cid)
                    merged_documents.append(doc)

        selected_documents = merged_documents
        queries_used = sub_queries
        per_sub_query_counts = {sq: len(docs) for sq, docs in sub_query_documents.items()}
    else:
        # Single-query retrieval (includes original question alongside rewritten query on retries)
        primary_query = sub_queries[0] if sub_queries else transformed_query
        search_queries: List[str] = [primary_query]
        if (
            not is_reflective_pass
            and rewrite_retry_count > 0
            and original_query
            and original_query != primary_query
        ):
            search_queries.append(original_query)

        logger.info(
            "Executing async retrieval for queries: %s with Top-K: %d",
            search_queries,
            top_k,
        )
        nested_results = await asyncio.gather(
            *[_fetch_documents_with_retry(query=q, top_k=top_k) for q in search_queries]
        )
        all_scored_docs: List[Tuple[Document, float]] = []
        for q, (scored_docs, filt_sources) in zip(search_queries, nested_results):
            if filt_sources:
                applied_source_filters[q] = filt_sources
            all_scored_docs.extend(scored_docs)

        selected_documents = _deduplicate_scored_docs(
            all_scored_docs, limit=top_k, matched_sub_query=primary_query
        )
        if primary_query:
            sub_query_documents[primary_query] = selected_documents
        queries_used = search_queries
        per_sub_query_counts = {primary_query: len(selected_documents)} if primary_query else {}

    logger.info(
        "Retrieved %d unique candidate documents across queries (source_filters=%s).",
        len(selected_documents),
        applied_source_filters,
    )

    log_entry: Dict[str, Any] = {
        "node": "retrieve_node",
        "collection": settings.QDRANT_COLLECTION_NAME,
        "hybrid": _collection_supports_hybrid(settings.QDRANT_COLLECTION_NAME),
        "queries_used": queries_used,
        "applied_source_filters": applied_source_filters,
        "retrieved_doc_count": len(selected_documents),
        "per_sub_query_counts": per_sub_query_counts,
        "success": len(selected_documents) > 0,
    }

    return {
        "documents": selected_documents,
        "sub_query_documents": sub_query_documents,
        "audit_logs": [log_entry],
    }
