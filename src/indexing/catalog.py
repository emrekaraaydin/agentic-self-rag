"""Document-agnostic automatic PDF profiler and dynamic catalog matcher (scales to 500+ PDFs)."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Set

import pymupdf

logger = logging.getLogger(__name__)

_GENERIC_META_TITLES = frozenset(
    {
        "",
        "document",
        "untitled",
        "publications office",
        "microsoft word",
        "acrobat",
        "pdf",
        "slide 1",
    }
)

_GENERIC_ACRONYMS = frozenset(
    {
        "THE", "AND", "FOR", "NOT", "ALL", "ANY", "ARE", "BUT", "CAN", "HAS",
        "HAD", "MAY", "ONE", "OUR", "OUT", "USE", "WHO", "YOU", "ITS", "WAS",
        "ART", "SEC", "ACT", "LAW", "EUR", "USD", "TRY", "PDF", "TXT", "DOC",
        "CFR", "USC", "FED", "REG", "VOL", "NO", "PART", "PAGE", "END", "SEE",
        "EEA", "OJ", "CELEX", "EN", "TR", "US", "EU", "UN", "EC", "TFEU",
        "SME", "SMES", "ICT", "API", "URL", "WWW", "HTTP", "HTTPS", "HTML",
        "RIN", "JKT", "FRM", "FMT", "SFMT", "PSN", "SGM", "ELI", "CALL", "GOTO",
        "DATE", "TIME", "TEXT", "DATA", "INFO", "RULE", "NOTE", "ITEM", "LIST",
        "FORM", "CODE", "AIM", "LAB", "EXP", "FIG", "TAB", "REF", "MAX", "MIN",
        "AVG", "TABLE", "ANNEX", "TITLE", "FINAL", "DRAFT", "FIGURE", "SECTION",
        "CHAPTER", "ARTICLE", "PART", "DNS", "TLD", "FDA", "IRB", "HHS", "NPRM",
        "ACCESS", "PORTAL", "ONLINE", "DOCS", "HELP", "HOME", "INDEX", "SITE",
    }
)

_FILENAME_NOISE = frozenset(
    {
        "celex", "txt", "pdf", "en", "tr", "oj", "final", "draft", "doc",
        "file", "copy", "v1", "v2", "v3", "rev", "manual", "guide", "law",
        "act", "rule", "reg", "dir", "intro", "introduction", "part", "chapter",
        "report", "paper", "book", "document", "text", "official", "journal",
        "lab",
    }
)

_VERDATE_NOISE_RE = re.compile(
    r"VerDate\s+.*?(?:PsN:\s*\S+|Rules\s+and\s+Regulations)",
    re.IGNORECASE,
)

# Universal pattern for defined document/statute acronyms in early pages:
# e.g., "Federal Standards Notification Act of 2020 (FSNA)"
_DEFINED_ACRO_RE = re.compile(
    r"\b([A-Z][a-z]+(?:\s+(?:of|and|for|the|on|in|to|\d{4}|[A-Z][a-z]+)){2,8})\s*\(([A-Z][A-Z0-9]{2,9})\)"
)

_PAREN_SKIP_PREFIXES = (
    "figure", "fig.", "table", "tab.", "annex", "appendix", "section", "article",
    "part ", "see ", "text with", "eea relevance", "legislative acts", "official journal",
)
_PAREN_SKIP_EXACT = frozenset({"eu", "ec", "eec", "eea", "en", "tr", "us"})


def _clean_line(text: str) -> str:
    text = _VERDATE_NOISE_RE.sub(" ", text or "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _trim_at_word_boundary(text: str, max_len: int = 120) -> str:
    text = _clean_line(text)
    if len(text) <= max_len:
        return text
    cut = text[:max_len].rsplit(" ", 1)[0].strip(" ,;:-")
    return cut or text[:max_len]


def _initialism(phrase: str) -> str:
    """Derive an acronym from content words of a multi-word title phrase."""
    words = re.findall(r"[A-Za-z0-9]+", phrase)
    content = [
        w for w in words
        if w.lower() not in {"of", "the", "and", "for", "on", "in", "to", "with", "by", "a", "an"}
    ]
    if 3 <= len(content) <= 6 and all(w[0].isalpha() for w in content):
        return "".join(w[0].upper() for w in content)
    return ""


def _extract_raw_pdf_signals(pdf_path: Path) -> Dict[str, Any]:
    """Extract raw title, cover/early text, statute identifiers, and defined acronyms from one PDF."""
    doc = pymupdf.open(str(pdf_path))
    try:
        page_count = len(doc)
        meta_title = _clean_line((doc.metadata or {}).get("title") or "")
        if meta_title.lower() in _GENERIC_META_TITLES or meta_title.lower() == pdf_path.stem.lower():
            meta_title = ""

        early_pages: List[str] = []
        for idx in range(min(8, page_count)):
            cleaned = _clean_line(doc[idx].get_text("text") or "")
            if cleaned:
                early_pages.append(cleaned)

        step = max(1, page_count // 120)
        body_chunks: List[str] = []
        for idx in range(0, page_count, step):
            body_chunks.append(_clean_line(doc[idx].get_text("text") or ""))
        body_text = "\n".join(body_chunks)
    finally:
        doc.close()

    early_text = "\n".join(early_pages[:6])
    p1_text = early_pages[0] if early_pages else ""
    p1_p3_text = "\n".join(early_pages[:3])

    # 1. Explicit parenthetical short names in title / page 1 (skipping Figure/Table/Annex refs)
    paren_candidates: List[str] = []
    title_source = f"{meta_title}\n{p1_text[:1200]}"
    for m in re.finditer(r"\(([A-Z][A-Za-z0-9\s\-]{3,65})\)", title_source):
        cand = _clean_line(m.group(1))
        low = cand.lower()
        if low in _PAREN_SKIP_EXACT or any(low.startswith(pref) for pref in _PAREN_SKIP_PREFIXES):
            continue
        if len(cand.split()) >= 2:
            paren_candidates.append(cand)
    paren_candidates = list(dict.fromkeys(paren_candidates))

    # 2. Defined document/statute acronyms in early pages: "Full Name (ACRONYM)"
    defined_acros: List[str] = []
    for m in _DEFINED_ACRO_RE.finditer(p1_p3_text[:10000]):
        expansion = m.group(1).strip()
        acro = m.group(2).strip()
        if acro in _GENERIC_ACRONYMS or len(acro) < 4:
            continue
        # Verify expansion looks like a document/act/law/rule/standard or matches initial letters
        exp_words = [w for w in re.findall(r"[A-Za-z]+", expansion) if w.lower() not in {"of", "and", "for", "the", "on", "in", "to"}]
        init_match = "".join(w[0].upper() for w in exp_words)
        if acro in init_match or init_match.startswith(acro[:3]):
            if re.search(r"\b(Act|Law|Rule|Regulation|Directive|Standard|Code|Protocol|Manual|System|Framework)\b", expansion, re.IGNORECASE):
                defined_acros.append(acro)
    defined_acros = list(dict.fromkeys(defined_acros))

    # 3. Formal statute / document identifiers from cover / early pages
    title_ids: Set[str] = set()
    primary_eu_id = ""
    eu_match = re.search(
        r"\b(REGULATION|DIRECTIVE)\s+\(EU\)\s+(\d{4}/\s*\d{2,5})\b",
        f"{meta_title} {p1_text[:1000]}",
        re.IGNORECASE,
    )
    if eu_match:
        kind = eu_match.group(1).capitalize()
        num = re.sub(r"\s+", "", eu_match.group(2))
        primary_eu_id = f"{kind} (EU) {num}"
        title_ids.add(num)

    # Law No. XXXX (in first 6 pages)
    law_match = re.search(r"\bLaw\s+No\.?\s*(\d{3,6})\b", early_text[:4500], re.IGNORECASE)
    if law_match:
        title_ids.add(f"law no. {law_match.group(1)}")
        title_ids.add(f"law {law_match.group(1)}")
        title_ids.add(law_match.group(1))

    # CFR Parts (e.g., "12 CFR Parts 100 and 200")
    cfr_parts: Set[str] = set()
    cfr_match = re.search(
        r"\b(\d{1,2})\s+CFR\s+Parts?\s+(\d{2,4})(?:\s+and\s+(\d{2,4}))?",
        p1_text[:1200],
        re.IGNORECASE,
    )
    if cfr_match:
        title_num = cfr_match.group(1)
        title_ids.add(f"{title_num} cfr")
        for grp in (cfr_match.group(2), cfr_match.group(3)):
            if grp:
                cfr_parts.add(grp)
                title_ids.add(f"part {grp}")

    # Leading numeric course/doc code (e.g., "123456789")
    lead_code = re.match(r"^(\d{6,12})\b", pdf_path.stem)
    if lead_code:
        title_ids.add(lead_code.group(1))

    # 4. Scan body acronym counts (after printer-noise removal!)
    acronym_counts: Counter[str] = Counter()
    for tok in re.findall(r"\b[A-Z]{2,9}(?:\d{1,2})?\b", body_text):
        if tok not in _GENERIC_ACRONYMS and not tok.isdigit():
            acronym_counts[tok] += 1

    # 5. Distinctive dotted section prefixes backed by CFR/Part numbers in the title
    section_prefixes: List[str] = []
    for part_num in sorted(cfr_parts):
        if len(re.findall(rf"\b{re.escape(part_num)}\.\d{{2,4}}\b", body_text)) >= 5:
            section_prefixes.append(f"{part_num}.")

    # 6. Filename stems (split camelCase, underscores, hyphens, dots)
    stem_clean = re.sub(r"(\.pdf)+$", "", pdf_path.name, flags=re.IGNORECASE)
    stem_tokens = [
        t.lower()
        for t in re.split(r"[_\-\.\s]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", stem_clean))
        if len(t) >= 4 and t.lower() not in _FILENAME_NOISE and not re.match(r"^\d{4}[a-z]\d+$", t.lower())
    ]

    # 7. Construct a compact, crystal-clear human-readable doc_title
    doc_title = ""
    if primary_eu_id and paren_candidates:
        doc_title = f"{primary_eu_id} — {paren_candidates[0]}"
    elif cfr_match:
        after_cfr = p1_text[cfr_match.start() : cfr_match.start() + 200]
        doc_title = _trim_at_word_boundary(after_cfr, 110)
    elif law_match:
        m_law_title = re.search(
            r"((?:The\s+)?[A-Z][A-Za-z\s]{4,60}Law\s+No\.?\s*\d{3,6})",
            early_text[:4500],
        )
        cover = p1_text[:60] if len(p1_text) <= 60 else ""
        if m_law_title:
            base_t = _clean_line(m_law_title.group(1))
            doc_title = f"{base_t} ({cover})" if cover else base_t
        else:
            doc_title = cover or f"Law No. {law_match.group(1)}"
    elif meta_title and len(meta_title) >= 12:
        cleaned_meta = re.sub(r"\(?Text with EEA relevance\.?\)?", "", meta_title, flags=re.IGNORECASE)
        doc_title = _trim_at_word_boundary(cleaned_meta, 110)
    else:
        # Clean page 1 heading up to first department/date/aim boilerplate
        m_head = p1_text
        doc_title = _trim_at_word_boundary(m_head or pdf_path.stem.replace("_", " "), 110)

    return {
        "source": pdf_path.name,
        "page_count": page_count,
        "doc_title": doc_title,
        "paren_candidates": paren_candidates,
        "defined_acros": defined_acros,
        "title_ids": sorted(title_ids),
        "cfr_parts": sorted(cfr_parts),
        "section_prefixes": section_prefixes,
        "acronym_counts": acronym_counts,
        "stem_tokens": stem_tokens,
        "p1_text": p1_text[:1000],
    }


def build_catalog_from_pdfs(
    data_dir: Path,
    collection_name: str = "rag_documents_v4",
    avgdl: float = 220.0,
) -> Dict[str, Any]:
    """Profile all PDFs in data_dir without hardcoded dictionaries using corpus-level uniqueness."""
    pdf_paths = sorted(Path(data_dir).glob("*.pdf"))
    raw_profiles = [_extract_raw_pdf_signals(p) for p in pdf_paths]

    corpus_acro_total: Counter[str] = Counter()
    stem_df: Counter[str] = Counter()
    for prof in raw_profiles:
        for acro, cnt in prof["acronym_counts"].items():
            corpus_acro_total[acro] += cnt
        for st in set(prof["stem_tokens"]):
            stem_df[st] += 1

    documents_out: List[Dict[str, Any]] = []
    for prof in raw_profiles:
        aliases: Set[str] = set()
        title_acronyms: List[str] = []

        # A) Explicit title/cover identifiers (owned exclusively by declaring document)
        for tid in prof["title_ids"]:
            aliases.add(tid.lower())

        # B) Parenthetical short titles + derived initialisms + space-collapsed variants
        for paren in prof["paren_candidates"]:
            low_p = paren.lower()
            aliases.add(low_p)
            m_alnum = re.search(r"\b([A-Za-z]{2,6})\s+(\d{1,3})\b", paren)
            if m_alnum:
                short_sp = f"{m_alnum.group(1).lower()} {m_alnum.group(2)}"
                short_ns = f"{m_alnum.group(1).lower()}{m_alnum.group(2)}"
                aliases.add(short_sp)
                aliases.add(short_ns)
                title_acronyms.append(short_ns.upper())

            init = _initialism(paren)
            if init and init not in _GENERIC_ACRONYMS:
                aliases.add(init.lower())
                if len(init) >= 4:
                    title_acronyms.append(init)

            # Combine top-frequency short doc acronym (e.g. "DS") + head noun ("Act") -> "DS Act"
            words = paren.split()
            if len(words) >= 3 and words[-1].lower() in {"act", "directive", "regulation", "rule", "code", "law"}:
                prefix_init = "".join(w[0].upper() for w in words[:-1] if w[0].isalpha())
                if 2 <= len(prefix_init) <= 4 and prof["acronym_counts"].get(prefix_init, 0) >= 15:
                    combo = f"{prefix_init.lower()} {words[-1].lower()}"
                    aliases.add(combo)
                    title_acronyms.append(f"{prefix_init} {words[-1]}")

        # C) Explicitly defined document/statute acronyms on early pages (e.g., "Federal ... Act (FSNA)")
        for acro in prof["defined_acros"]:
            cnt = prof["acronym_counts"].get(acro, 0)
            share = cnt / max(1, corpus_acro_total[acro])
            if share >= 0.85:
                aliases.add(acro.lower())
                if acro not in title_acronyms:
                    title_acronyms.append(acro)

        # D) Corpus-unique filename stems (e.g., "statute", "handbook")
        for st in prof["stem_tokens"]:
            if stem_df[st] == 1 and len(st) >= 4 and not st.isdigit():
                aliases.add(st)
                if len(st) <= 6 and st.isalpha() and st.upper() not in title_acronyms and not title_acronyms:
                    title_acronyms.append(st.upper())

        # Enrich doc_title with derived short tag
        doc_title = prof["doc_title"]
        for short_tag in title_acronyms[:2]:
            if short_tag.lower() not in doc_title.lower():
                doc_title = f"{doc_title} ({short_tag})"

        clean_aliases = sorted(
            a for a in aliases
            if len(a) >= 3 and a.upper() not in _GENERIC_ACRONYMS
        )

        documents_out.append(
            {
                "source": prof["source"],
                "doc_title": doc_title,
                "page_count": prof["page_count"],
                "aliases": clean_aliases,
                "section_prefixes": prof["section_prefixes"],
            }
        )

    # Guarantee unambiguous ownership: drop any alias accidentally claimed by >=2 docs
    alias_owners: Dict[str, List[str]] = {}
    for entry in documents_out:
        for a in entry["aliases"]:
            alias_owners.setdefault(a, []).append(entry["source"])
    for entry in documents_out:
        entry["aliases"] = [a for a in entry["aliases"] if len(alias_owners.get(a, [])) == 1]

    return {
        "collection_name": collection_name,
        "avgdl": round(float(avgdl), 2),
        "document_count": len(documents_out),
        "documents": documents_out,
    }


def save_catalog(catalog: Dict[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)
    load_catalog.cache_clear()
    logger.info("Saved automatic document catalog (%d docs) to %s", catalog.get("document_count", 0), path)


@lru_cache(maxsize=4)
def load_catalog(path_str: str) -> Dict[str, Any]:
    path = Path(path_str)
    if not path.exists():
        return {"avgdl": 220.0, "documents": []}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_doc_title_map(catalog: Dict[str, Any]) -> Dict[str, str]:
    return {
        str(item["source"]): str(item.get("doc_title") or item["source"])
        for item in catalog.get("documents", [])
        if item.get("source")
    }


def match_catalog_sources(query: str, catalog: Dict[str, Any]) -> List[str]:
    """Return high-confidence matching PDF source filenames for a query, or [] if none match."""
    q_norm = re.sub(r"\s+", " ", (query or "").strip()).lower()
    if not q_norm:
        return []

    matched: List[str] = []
    for entry in catalog.get("documents", []):
        source = str(entry.get("source") or "")
        if not source:
            continue
        hit = False
        for alias in entry.get("aliases", []):
            pattern = r"(?<![a-z0-9])" + re.escape(alias.lower()) + r"(?![a-z0-9])"
            if re.search(pattern, q_norm):
                hit = True
                break
        if not hit:
            for prefix in entry.get("section_prefixes", []):
                pattern = r"(?<![a-z0-9])" + re.escape(prefix.lower()) + r"\d{2,4}(?![a-z0-9])"
                if re.search(pattern, q_norm):
                    hit = True
                    break
        if hit and source not in matched:
            matched.append(source)

    return matched
