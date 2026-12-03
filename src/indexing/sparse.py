"""Deterministic offline BM25 sparse tokenizer and Qdrant SparseVector builder (0 MB VRAM)."""

from __future__ import annotations

import re
import zlib
from collections import Counter
from typing import Dict, Iterable, List, Tuple

from qdrant_client.http import models as rest_models

# General English/Turkish stopwords (document-agnostic)
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
        "did", "do", "does", "for", "from", "had", "has", "have", "he", "her",
        "here", "him", "his", "how", "if", "in", "into", "is", "it", "its",
        "may", "more", "most", "must", "no", "not", "of", "on", "or", "other",
        "our", "out", "over", "shall", "she", "should", "so", "some", "such",
        "than", "that", "the", "their", "them", "then", "there", "these", "they",
        "this", "those", "through", "to", "under", "up", "was", "we", "were",
        "what", "when", "where", "which", "while", "who", "whom", "why", "will",
        "with", "within", "without", "would",
        # Turkish function words
        "ve", "veya", "ile", "bir", "bu", "su", "o", "da", "de", "mi", "mu",
        "mı", "mü", "için", "gibi", "daha", "en", "çok", "olarak", "kadar",
        "olan", "olanlar", "üzere", "göre", "ancak", "fakat", "ama", "ne",
        "nasıl", "neden", "hangi", "kim", "ise", "her", "hiç",
    }
)

# Regex patterns capturing exact legal/technical/numeric identifiers alongside plain words
_EXACT_ID_RE = re.compile(
    r"""
    \b\d+\^\d+\b                             # scientific powers: 10^25
    | \b\d{4}/\d{2,5}\b                      # EU/ISO identifiers: 2016/679, 2024/1689
    | \b\d+\.\d+(?:\([a-z0-9]+\))*\b         # dotted sections: 164.514(e), 164.528
    | \b\d+(?:\([a-z0-9]+\))+\b              # parenthesized articles: 83(5), 99(3)(a)
    | \b\d+(?:-\d+)?\([a-z0-9]+\)\b          # ranges with paragraphs
    """,
    re.IGNORECASE | re.VERBOSE,
)

_PREFIX_NUM_RE = re.compile(
    r"\b(article|articles|art|section|sec|part|parts|chapter|annex|recital|law|madde|fıkra|cfr|nis|iso|iec)\s*\.?\s*(?:no\.?\s*)?(\d+(?:\.\d+)?(?:\([a-z0-9]+\))?)",
    re.IGNORECASE,
)

_ALNUM_SPLIT_RE = re.compile(r"\b([a-z]{2,8})(\d{1,4})\b", re.IGNORECASE)
_SPACE_JOIN_RE = re.compile(r"\b([a-z]{2,6})\s+(\d{1,4})\b", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z0-9çğıöşü]+(?:[-/\.][a-z0-9çğıöşü]+)*", re.IGNORECASE)

_PREFIX_CANON = {
    "articles": "article",
    "art": "article",
    "sec": "section",
    "parts": "part",
}


def _normalize_text(text: str) -> str:
    text = (text or "").replace("\u2013", "-").replace("\u2014", "-").replace("§", " section ")
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def tokenize_for_bm25(text: str) -> Tuple[List[str], set[str]]:
    """Tokenize text preserving exact section/statute/scientific identifiers.

    Returns (tokens, identifier_tokens) where identifier_tokens receive a mild
    query-time boost for exact citation recall.
    """
    norm = _normalize_text(text)
    if not norm:
        return [], set()

    tokens: List[str] = []
    id_tokens: set[str] = set()

    # 1. Preserve exact compound identifiers (e.g., 10^25, 2016/679, 164.514(e), 83(5))
    for match in _EXACT_ID_RE.finditer(norm):
        raw = match.group(0)
        tokens.append(raw)
        id_tokens.add(raw)
        # Also emit base without trailing parentheticals (e.g., 164.514(e) -> 164.514, 83(5) -> 83_5, 83)
        base = re.sub(r"\([^)]*\)", "", raw)
        if base and base != raw:
            tokens.append(base)
            id_tokens.add(base)
        flat = re.sub(r"[()]+", "_", raw).strip("_")
        if flat and flat != raw:
            tokens.append(flat)
            id_tokens.add(flat)

    # 2. Compound legal/technical prefix + number pairs (e.g., "Article 83(5)" -> "article_83", "article_83_5")
    for match in _PREFIX_NUM_RE.finditer(norm):
        prefix = _PREFIX_CANON.get(match.group(1), match.group(1))
        num_full = match.group(2)
        num_base = re.sub(r"\([^)]*\)", "", num_full)
        comp_base = f"{prefix}_{num_base}"
        tokens.append(comp_base)
        id_tokens.add(comp_base)
        if num_full != num_base:
            comp_full = f"{prefix}_{re.sub(r'[()]+', '_', num_full).strip('_')}"
            tokens.append(comp_full)
            id_tokens.add(comp_full)

    # 3. Bi-directional alphanumeric joining/splitting ("NIS 2" <-> "nis2", "ISO 27001" <-> "iso27001")
    for match in _SPACE_JOIN_RE.finditer(norm):
        w, n = match.group(1), match.group(2)
        if w not in _STOPWORDS:
            joined = f"{w}{n}"
            tokens.append(joined)
            id_tokens.add(joined)

    for match in _ALNUM_SPLIT_RE.finditer(norm):
        w, n = match.group(1), match.group(2)
        if w not in _STOPWORDS:
            tokens.append(w)
            tokens.append(n)
            id_tokens.add(match.group(0))

    # 4. Standard word & numeric tokens
    for tok in _WORD_RE.findall(norm):
        if tok in _STOPWORDS:
            continue
        if len(tok) < 2 and not tok.isdigit():
            continue
        tokens.append(tok)
        if any(ch.isdigit() for ch in tok):
            id_tokens.add(tok)
            # Split slash/hyphen compounds into sub-tokens too
            for part in re.split(r"[-/.]", tok):
                if len(part) >= 2 and part not in _STOPWORDS:
                    tokens.append(part)

    return tokens, id_tokens


def hash_token(token: str) -> int:
    """Map a token deterministically to a 31-bit non-negative Qdrant sparse index."""
    return zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF


def compute_corpus_avgdl(texts: Iterable[str]) -> float:
    """Compute average BM25 tokenized document length across a corpus."""
    total_len = 0
    count = 0
    for text in texts:
        toks, _ = tokenize_for_bm25(text)
        total_len += len(toks)
        count += 1
    return (total_len / count) if count > 0 else 220.0


_SECTION_HEADER_ARTICLE_RE = re.compile(
    r"Section:\s*(Article|Section|Chapter|Annex|Part|Madde)\s+(\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_SECTION_HEADER_CFR_RE = re.compile(
    r"Section:\s*§+\s*(\d+\.\d+)\b",
    re.IGNORECASE,
)
_BODY_NUM_PARA_RE = re.compile(r"(?:^|\n)\s*(\d{1,2})\.\s+")
_BODY_SUB_LETTER_RE = re.compile(r"(?:^|\n)\s*(?:-\s*)?\(([a-z])\)(?:\((\d{1,2})\))?")


def _extract_structural_clause_tokens(text: str) -> List[str]:
    """Pair a chunk's declared [Section: ...] anchor with its own body paragraph/subsection labels.

    Document-agnostic: enables BM25 queries like 'Article 83(4)' or '§ 164.514(e)' to hit the
    ACTUAL defining clause chunk (which writes 'Article 83' in its header and '4. ...' in its body)
    rather than only distant cross-references mentioning 'Article 83(4)'.
    """
    header_line = (text or "").splitlines()[0] if text else ""
    if "Section:" not in header_line:
        return []

    extra: List[str] = []
    m_art = _SECTION_HEADER_ARTICLE_RE.search(header_line)
    if m_art:
        prefix = _PREFIX_CANON.get(m_art.group(1).lower(), m_art.group(1).lower())
        art_num = m_art.group(2)
        extra.extend([f"{prefix}_{art_num}", f"{prefix}_{art_num}"])
        para_nums = list(dict.fromkeys(_BODY_NUM_PARA_RE.findall(text)))[:12]
        for pnum in para_nums:
            extra.extend(
                [
                    f"{prefix}_{art_num}_{pnum}",
                    f"{art_num}({pnum})",
                    f"{art_num}_{pnum}",
                ]
            )
            # Also pair single-letter sub-clauses when a paragraph contains '(f)' etc.
        sub_letters = list(dict.fromkeys(m[0] for m in _BODY_SUB_LETTER_RE.findall(text)))[:10]
        if len(para_nums) <= 3:
            for pnum in para_nums:
                for let in sub_letters:
                    extra.append(f"{art_num}({pnum})({let})")
                    extra.append(f"{art_num}_{pnum}_{let}")

    m_cfr = _SECTION_HEADER_CFR_RE.search(header_line)
    if m_cfr:
        cfr_num = m_cfr.group(1)
        extra.extend([cfr_num, f"section_{cfr_num}", f"section_{cfr_num}"])
        for let, sub_num in _BODY_SUB_LETTER_RE.findall(text)[:15]:
            extra.extend([f"{cfr_num}({let})", f"{cfr_num}_{let}", f"section_{cfr_num}_{let}"])
            if sub_num:
                extra.append(f"{cfr_num}({let})({sub_num})")

    return extra


def build_document_sparse_vector(
    text: str,
    avgdl: float = 220.0,
    k1: float = 1.2,
    b: float = 0.75,
) -> rest_models.SparseVector:
    """Build a BM25 TF-saturated Qdrant SparseVector (paired with Qdrant Modifier.IDF)."""
    tokens, _ = tokenize_for_bm25(text)
    tokens.extend(_extract_structural_clause_tokens(text))
    if not tokens:
        return rest_models.SparseVector(indices=[], values=[])

    dl = len(tokens)
    norm_avgdl = max(1.0, float(avgdl))
    counts = Counter(tokens)

    # Accumulate by hashed index (gracefully handles ultra-rare 31-bit hash collisions)
    bucket: Dict[int, float] = {}
    denom_base = k1 * (1.0 - b + b * (dl / norm_avgdl))
    for tok, tf in counts.items():
        weight = (tf * (k1 + 1.0)) / (tf + denom_base)
        idx = hash_token(tok)
        bucket[idx] = bucket.get(idx, 0.0) + float(weight)

    sorted_items = sorted(bucket.items())
    return rest_models.SparseVector(
        indices=[i for i, _ in sorted_items],
        values=[round(v, 5) for _, v in sorted_items],
    )


def build_query_sparse_vector(
    query: str,
    identifier_boost: float = 1.6,
) -> rest_models.SparseVector:
    """Build a Qdrant SparseVector for query-side BM25 search with exact citation boost."""
    tokens, id_tokens = tokenize_for_bm25(query)
    if not tokens:
        return rest_models.SparseVector(indices=[], values=[])

    counts = Counter(tokens)
    bucket: Dict[int, float] = {}
    for tok, tf in counts.items():
        # Mild sublinear query TF + boost on exact section/statute/number tokens
        base_w = 1.0 if tf == 1 else (1.0 + 0.25 * (tf - 1))
        weight = base_w * (identifier_boost if tok in id_tokens else 1.0)
        idx = hash_token(tok)
        bucket[idx] = max(bucket.get(idx, 0.0), float(weight))

    sorted_items = sorted(bucket.items())
    return rest_models.SparseVector(
        indices=[i for i, _ in sorted_items],
        values=[round(v, 5) for _, v in sorted_items],
    )
