"""Structure-aware two-stage Markdown splitter with cross-page section tracking and orphan-header merging."""

from __future__ import annotations

import logging
import re
import uuid
from typing import Dict, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

logger = logging.getLogger(__name__)

# --- Chunking Parameters ---
CHUNK_SIZE: int = 1600
CHUNK_OVERLAP: int = 250

HEADERS_TO_SPLIT_ON: list[tuple[str, str]] = [
    ("#", "header_1"),
    ("##", "header_2"),
    ("###", "header_3"),
]

# Standalone structural identifier lines (e.g. '# _Article 13_', '_Article 83_', '## CHAPTER IV', 'Annex III')
_STANDALONE_STRUCT_RE = re.compile(
    r"^(?:#{1,6}\s+)?[*_]{0,2}"
    r"((?:Article|Section|Chapter|Annex|Part|Title|Experiment|Madde|Bölüm)\s+[A-Z0-9][A-Za-z0-9.\-]*)"
    r"[*_]{0,2}\s*$",
    re.IGNORECASE,
)

# Standalone bold or bulleted CFR / statutory section headings without Markdown '#' prefix
# e.g. '**§ 164.514 Other requirements...**' or '- **§ 164.528 Accounting...**'
_BOLD_CFR_HEADING_RE = re.compile(
    r"^(?:[-*•]\s+)?[*_]{1,2}(§+\s*\d+\.\d+[A-Za-z0-9()]*\s+[^\n]{4,140}?)[*_]{1,2}\s*$"
)

# Any Markdown heading line
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")

# Structural anchor pattern for cross-page section tracking (matches Articles, CFR §§, Chapters, Annexes, etc.)
_SECTION_ANCHOR_RE = re.compile(
    r"\b(?:Article|Section|Chapter|Annex|Part|Experiment|Madde|Bölüm)\s+[A-Z0-9][A-Za-z0-9.\-]*|§+\s*\d+\.\d+[A-Za-z0-9()]*",
    re.IGNORECASE,
)

_MIN_STANDALONE_BODY_CHARS = 50


# --- Splitter Factories ---
def get_markdown_header_splitter() -> MarkdownHeaderTextSplitter:
    """Return a splitter that segments text along Markdown heading levels."""
    return MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS_TO_SPLIT_ON,
        strip_headers=False,
    )


def get_recursive_text_splitter() -> RecursiveCharacterTextSplitter:
    """Return a character splitter enforcing CHUNK_SIZE and CHUNK_OVERLAP bounds."""
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        is_separator_regex=False,
        separators=["\n\n", "\n", " ", ""],
    )


def _strip_md_emphasis(text: str) -> str:
    """Remove Markdown emphasis wrappers (*, _) and collapse whitespace."""
    cleaned = re.sub(r"[*_`]+", "", text or "")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip(" -—:")


def _normalize_structural_headings(page_text: str) -> str:
    """Repair PDF-to-Markdown heading splits before MarkdownHeaderTextSplitter runs.

    1. Merges consecutive standalone structural identifiers (e.g. '# _Article 83_' or '_Article 83_')
       with an immediately following title heading ('# **General conditions...**') into ONE heading:
       '## Article 83 — General conditions...' so the article number is never orphaned or overwritten.
    2. Promotes standalone non-heading structural lines ('_Article 83_', '**§ 164.514 ...**') to '## ...'
       headings so they bind to their own following body instead of the tail of the prior chunk.
    """
    lines = page_text.splitlines()
    out: List[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i].strip()

        # Case 1: Standalone structural ID line (Article N / Chapter X / Section N / Annex N)
        m_struct = _STANDALONE_STRUCT_RE.fullmatch(line)
        if m_struct:
            label = _strip_md_emphasis(m_struct.group(1))
            is_major = bool(re.match(r"^(?:Chapter|Annex|Part|Title|Bölüm)\b", label, re.IGNORECASE))
            level = "#" if is_major else "##"

            # Look ahead past blank lines for a paired title heading
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1

            if j < n:
                next_line = lines[j].strip()
                m_next_head = _MD_HEADING_RE.match(next_line)
                # Merge if next line is a heading AND is not itself another standalone structural ID
                if m_next_head and not _STANDALONE_STRUCT_RE.fullmatch(next_line):
                    title_clean = _strip_md_emphasis(m_next_head.group(2))
                    if title_clean and title_clean.lower() != label.lower():
                        out.append(f"{level} {label} — {title_clean}")
                    else:
                        out.append(f"{level} {label}")
                    i = j + 1
                    continue

            out.append(f"{level} {label}")
            i += 1
            continue

        # Case 2: Standalone bold/bulleted CFR section header ('**§ 164.514 Other requirements...**')
        m_cfr = _BOLD_CFR_HEADING_RE.fullmatch(line)
        if m_cfr:
            clean_cfr = _strip_md_emphasis(m_cfr.group(1))
            out.append(f"## {clean_cfr}")
            i += 1
            continue

        # Case 3: Heading line containing '§ 164.xxx' — normalize emphasis so breadcrumbs stay crisp
        m_head = _MD_HEADING_RE.match(line)
        if m_head and "§" in m_head.group(2):
            clean_h = _strip_md_emphasis(m_head.group(2))
            out.append(f"## {clean_h}")
            i += 1
            continue

        out.append(lines[i])
        i += 1

    return "\n".join(out)


def _body_chars_without_headings(text: str) -> int:
    """Count non-heading body characters in a split block to detect orphan header-only blocks."""
    body_lines = [
        l.strip()
        for l in (text or "").splitlines()
        if l.strip() and not _MD_HEADING_RE.match(l.strip())
    ]
    return sum(len(l) for l in body_lines)


def _merge_orphan_header_splits(splits: List[Document]) -> List[Document]:
    """Merge heading-only / near-empty header blocks forward into the following content block."""
    if len(splits) <= 1:
        return splits

    merged: List[Document] = []
    pending_text: List[str] = []
    pending_meta: Dict[str, str] = {}

    for sp in splits:
        if _body_chars_without_headings(sp.page_content) < _MIN_STANDALONE_BODY_CHARS:
            pending_text.append(sp.page_content.strip())
            for _, hkey in HEADERS_TO_SPLIT_ON:
                if sp.metadata.get(hkey):
                    pending_meta[hkey] = str(sp.metadata[hkey])
            continue

        if pending_text:
            combined_content = "\n\n".join(pending_text + [sp.page_content.strip()])
            combined_meta = dict(sp.metadata)
            for hkey, hval in pending_meta.items():
                if hkey not in combined_meta or not combined_meta[hkey]:
                    combined_meta[hkey] = hval
            merged.append(Document(page_content=combined_content, metadata=combined_meta))
            pending_text = []
            pending_meta = {}
        else:
            merged.append(sp)

    # If trailing heading(s) sit at the very end of a page, keep them attached to previous block or carry out
    if pending_text:
        if merged:
            tail = "\n\n".join(pending_text)
            merged[-1] = Document(
                page_content=f"{merged[-1].page_content}\n\n{tail}",
                metadata=dict(merged[-1].metadata),
            )
        else:
            merged.append(splits[-1])

    return merged


def _extract_section_from_headers(meta: Dict[str, object]) -> Optional[str]:
    """Extract the most specific clean section title from chunk header metadata."""
    # Prefer deepest header containing an explicit structural anchor (Article / § / Section / Annex)
    ordered = [
        _strip_md_emphasis(str(meta[hkey]))
        for _, hkey in reversed(HEADERS_TO_SPLIT_ON)
        if meta.get(hkey)
    ]
    for h in ordered:
        if _SECTION_ANCHOR_RE.search(h):
            return h[:140]
    return ordered[0][:140] if ordered else None


def _extract_trailing_section_from_text(text: str) -> Optional[str]:
    """Detect the latest structural heading line in a page's normalized markdown for next-page carryover."""
    last_heading: Optional[str] = None
    for line in (text or "").splitlines():
        m_head = re.match(r"^(#{1,4})\s+(.+)$", line.strip())
        if not m_head:
            continue
        clean = _strip_md_emphasis(m_head.group(2))
        if clean:
            last_heading = clean[:140]
    return last_heading


# --- Two-Stage Chunking Pipeline ---
def chunk_documents(documents: List[Document]) -> List[Document]:
    """Split pages by normalized Markdown headers with cross-page active-section tracking."""
    if not documents:
        logger.warning("Empty document list provided for splitting.")
        return []

    header_splitter = get_markdown_header_splitter()
    text_splitter = get_recursive_text_splitter()
    processed_chunks: List[Document] = []

    # Track active section per source PDF across page boundaries
    current_source: Optional[str] = None
    carried_section: Optional[str] = None

    for doc in documents:
        source_name = str(doc.metadata.get("source") or "")
        if source_name != current_source:
            current_source = source_name
            carried_section = None

        normalized_text = _normalize_structural_headings(doc.page_content)

        # Stage 1: Split normalized page content along Markdown headings
        header_splits = header_splitter.split_text(normalized_text)
        if not header_splits:
            header_splits = [Document(page_content=normalized_text, metadata=dict(doc.metadata))]
        else:
            for split_doc in header_splits:
                for key, value in doc.metadata.items():
                    if key not in split_doc.metadata:
                        split_doc.metadata[key] = value

        # Merge tiny/orphan header-only splits forward so headings never detach from their body
        header_splits = _merge_orphan_header_splits(header_splits)

        # Resolve active section for each header block, inheriting previous page's section on mid-article continuations
        resolved_blocks: List[Tuple[Document, Optional[str]]] = []
        active_sec = carried_section
        for sp in header_splits:
            explicit_sec = _extract_section_from_headers(sp.metadata)
            if explicit_sec:
                active_sec = explicit_sec
                block_section = explicit_sec
            else:
                block_section = active_sec
            resolved_blocks.append((sp, block_section))

        # Update carried_section for the next page (prefer last explicit structural heading on this page)
        page_last_anchor = _extract_trailing_section_from_text(normalized_text)
        if page_last_anchor:
            carried_section = page_last_anchor
        elif active_sec:
            carried_section = active_sec

        # Stage 2: Sub-divide each heading block according to CHUNK_SIZE and inject full contextual header
        for sp, block_section in resolved_blocks:
            sub_chunks = text_splitter.split_documents([sp])
            for chunk in sub_chunks:
                chunk.metadata["chunk_id"] = str(uuid.uuid4())
                if block_section:
                    chunk.metadata["section"] = block_section

                # Stage 3: Prepend non-redundant secondary breadcrumb if deeper than block_section
                active_headers = [
                    _strip_md_emphasis(str(chunk.metadata[header_key]))
                    for _, header_key in HEADERS_TO_SPLIT_ON
                    if header_key in chunk.metadata and chunk.metadata[header_key]
                ]
                if active_headers:
                    deepest_header = active_headers[-1]
                    header_context = " > ".join(active_headers)
                    if (
                        deepest_header
                        and deepest_header != block_section
                        and not chunk.page_content.lstrip().startswith(deepest_header)
                    ):
                        chunk.page_content = f"[{header_context}]\n{chunk.page_content}"

                # Stage 4: Prepend unified Document + Page + Active Section header for dense, BM25 & FlashRank
                doc_title = str(chunk.metadata.get("doc_title") or "").strip()
                page_num = chunk.metadata.get("page")
                if not chunk.page_content.lstrip().startswith("[Document:"):
                    parts: List[str] = []
                    if doc_title:
                        parts.append(f"Document: {doc_title}")
                    if page_num is not None:
                        parts.append(f"Page {page_num}")
                    if block_section:
                        parts.append(f"Section: {block_section}")
                    if parts:
                        chunk.page_content = f"[{' | '.join(parts)}]\n{chunk.page_content}"

                processed_chunks.append(chunk)

    logger.info("Split %d document(s) into %d chunk(s).", len(documents), len(processed_chunks))
    return processed_chunks
