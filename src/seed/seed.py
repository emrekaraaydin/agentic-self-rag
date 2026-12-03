"""Offline Qdrant ingestion pipeline for PDF profiling, chunking, dense+BM25 embedding, and upsert."""

import asyncio
import logging
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as rest_models

import config.settings
from src.indexing.catalog import (
    build_catalog_from_pdfs,
    get_doc_title_map,
    save_catalog,
)
from src.indexing.loader import load_all_pdfs
from src.indexing.sparse import build_document_sparse_vector, compute_corpus_avgdl
from src.indexing.splitter import chunk_documents
from src.indexing.vector_store import get_async_qdrant_client, get_embedding_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# --- Batch Constants ---
EMBED_BATCH_SIZE = 64
UPSERT_BATCH_SIZE = 200


async def seed_vector_store() -> None:
    """Build automatic PDF catalog, recreate hybrid Qdrant collection, embed dense+BM25, and upsert."""
    client: AsyncQdrantClient = get_async_qdrant_client()
    collection_name = config.settings.QDRANT_COLLECTION_NAME
    catalog_path = config.settings.CATALOG_PATH

    project_root = Path(__file__).resolve().parents[2]
    data_dir = project_root / "data"

    # 1. Build automatic document-agnostic catalog from all PDFs in data/
    logger.info("Profiling PDFs in '%s' to build automatic document catalog...", data_dir)
    catalog = build_catalog_from_pdfs(data_dir=data_dir, collection_name=collection_name)
    doc_title_map = get_doc_title_map(catalog)
    for item in catalog.get("documents", []):
        logger.info(
            "Cataloged %-52s | title=%s | aliases=%s | prefixes=%s",
            item["source"],
            item["doc_title"][:75],
            item["aliases"][:6],
            item["section_prefixes"],
        )

    # 2. Load PDFs with superscript repair & document titles, then chunk with contextual headers
    logger.info("Loading documents from '%s'...", data_dir)
    raw_documents: List[Document] = load_all_pdfs(data_dir, doc_title_map=doc_title_map)

    if not raw_documents:
        logger.warning("No documents found in '%s'. Exiting seed process.", data_dir)
        return

    chunked_documents: List[Document] = chunk_documents(raw_documents)
    avgdl = compute_corpus_avgdl(doc.page_content for doc in chunked_documents)
    catalog["avgdl"] = round(avgdl, 2)
    catalog["chunk_count"] = len(chunked_documents)
    save_catalog(catalog, catalog_path)
    logger.info("Computed corpus BM25 avgdl=%.2f across %d chunks.", avgdl, len(chunked_documents))

    # 3. Reset and initialize hybrid Qdrant collection (named 'dense' + named 'sparse' with Modifier.IDF)
    logger.info("Connecting to Qdrant via gRPC...")
    collections_response = await client.get_collections()
    existing_collections = [c.name for c in collections_response.collections]

    if collection_name in existing_collections:
        logger.info("Collection '%s' already exists. Deleting for a fresh hybrid build...", collection_name)
        await client.delete_collection(collection_name=collection_name)

    logger.info("Creating hybrid collection '%s' (dense cosine + BM25 sparse IDF)...", collection_name)
    await client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": rest_models.VectorParams(
                size=config.settings.VECTOR_DIMENSION,
                distance=rest_models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "sparse": rest_models.SparseVectorParams(
                modifier=rest_models.Modifier.IDF,
            )
        },
    )
    await client.create_payload_index(
        collection_name=collection_name,
        field_name="source",
        field_schema=rest_models.PayloadSchemaType.KEYWORD,
    )
    logger.info("Hybrid collection '%s' and keyword payload index on 'source' ready.", collection_name)

    # 4. Generate dense embeddings (Ollama Nomic) and offline deterministic BM25 sparse vectors
    logger.info(
        "Generating dense embeddings via Ollama ('%s') in batches of %d...",
        config.settings.EMBEDDING_MODEL,
        EMBED_BATCH_SIZE,
    )
    embedding_client = get_embedding_model()

    texts_to_embed = [f"search_document: {doc.page_content}" for doc in chunked_documents]
    dense_vectors: List[List[float]] = []
    total_chunks = len(texts_to_embed)
    for start_idx in range(0, total_chunks, EMBED_BATCH_SIZE):
        batch_texts = texts_to_embed[start_idx : start_idx + EMBED_BATCH_SIZE]
        batch_vectors = await embedding_client.aembed_documents(batch_texts)
        dense_vectors.extend(batch_vectors)
        logger.info("Embedded %d/%d chunks...", min(start_idx + len(batch_texts), total_chunks), total_chunks)

    logger.info("Building offline deterministic BM25 sparse vectors (0 MB VRAM)...")
    sparse_vectors = [
        build_document_sparse_vector(doc.page_content, avgdl=avgdl)
        for doc in chunked_documents
    ]

    # 5. Build Qdrant points with flattened top-level metadata for LangChain & Qdrant Filter compatibility
    points = [
        rest_models.PointStruct(
            id=doc.metadata["chunk_id"],
            vector={
                "dense": dense_vec,
                "sparse": sparse_vec,
            },
            payload={
                "page_content": doc.page_content,
                "metadata": doc.metadata,
                **doc.metadata,
            },
        )
        for doc, dense_vec, sparse_vec in zip(chunked_documents, dense_vectors, sparse_vectors)
    ]

    # 6. Upsert points to Qdrant in batches
    total_points = len(points)
    logger.info("Upserting %d hybrid points into Qdrant in batches of %d...", total_points, UPSERT_BATCH_SIZE)
    for start_idx in range(0, total_points, UPSERT_BATCH_SIZE):
        batch_points = points[start_idx : start_idx + UPSERT_BATCH_SIZE]
        await client.upsert(
            collection_name=collection_name,
            points=batch_points,
        )
        logger.info("Upserted %d/%d points...", min(start_idx + len(batch_points), total_points), total_points)

    logger.info(
        "Hybrid seeding completed successfully! Collection='%s' | Points=%d | Catalog='%s'",
        collection_name,
        total_points,
        catalog_path,
    )


if __name__ == "__main__":
    asyncio.run(seed_vector_store())
