"""PDF-to-Markdown ingestion helpers powered by PyMuPDF4LLM with superscript repair & document titles."""

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pymupdf
import pymupdf4llm
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

_VERDATE_HEADER_RE = re.compile(
    r"VerDate\s+.*?(?:PsN:\s*\S+)",
    re.IGNORECASE,
)

# Universal running page header/footer noise lines
_RUNNING_CHROME_LINE_RE = re.compile(
    r"^(?:"
    r"ELI:\s*https?://\S+"
    r"|Official Journal of the European Union"
    r"|OJ\s+[LC]\s+\d{1,4}/\d{1,4}"
    r"|L\s+\d{2,4}/\d{1,4}"
    r"|(?-i:EN)"
    r"|\*{0,2}(?:\d{4,6}\s+)?Federal Register\*{0,2}(?:\s*/\s*Vol\.\s*\d+.*)?"
    r"|/\s*Vol\.\s*\d+,\s*No\.\s*\d+.*"
    r")$",
    re.IGNORECASE,
)


# --- Markdown Cleanup & Superscript Preservation ---
def clean_markdown_artifacts(text: str, page_number: Optional[int] = None) -> str:
    """Preserve superscript powers (10^25), repair soft hyphens, and strip running page chrome."""
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
    # Repair PDF soft hyphens that split legal/technical terms across line wraps
    text = re.sub(r"\u00ad\s*", "", text)
    # Preserve HTML superscript tags before stripping generic HTML tags
    text = re.sub(r"(\d)\s*<sup>\s*([+-]?\d{1,3})\s*</sup>", r"\1^\2", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = _VERDATE_HEADER_RE.sub(" ", text)

    cleaned_lines: List[str] = []
    for raw_line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line:
            cleaned_lines.append("")
            continue
        if _RUNNING_CHROME_LINE_RE.fullmatch(line):
            continue
        cleaned_lines.append(line)

    # Strip trailing bare page number echoing the current page (e.g. standalone '32' footer)
    while cleaned_lines and not cleaned_lines[-1]:
        cleaned_lines.pop()
    if page_number is not None and cleaned_lines and cleaned_lines[-1] == str(page_number):
        cleaned_lines.pop()

    out = "\n".join(cleaned_lines)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def _detect_numeric_superscripts(pdf_path: Path) -> Dict[int, List[Tuple[str, str]]]:
    """Scan PyMuPDF span flags (flags & 1) to find numeric powers like 10^25 per 1-based page."""
    found: Dict[int, List[Tuple[str, str]]] = {}
    doc = pymupdf.open(str(pdf_path))
    try:
        for page_idx, page in enumerate(doc):
            pairs: List[Tuple[str, str]] = []
            for block in page.get_text("dict").get("blocks", []):
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    for idx in range(1, len(spans)):
                        cur = spans[idx]
                        prev = spans[idx - 1]
                        exp_txt = (cur.get("text") or "").strip()
                        base_txt = (prev.get("text") or "").rstrip()
                        is_super = bool(cur.get("flags", 0) & 1) or (
                            cur.get("size", 10.0) < prev.get("size", 10.0) * 0.78
                            and cur.get("bbox", [0, 0, 0, 0])[1] < prev.get("bbox", [0, 0, 0, 0])[1]
                        )
                        if is_super and re.fullmatch(r"\d{2,3}", exp_txt):
                            m_base = re.search(r"(\b10|\b2)$", base_txt)
                            if m_base:
                                pairs.append((m_base.group(1), exp_txt))
            if pairs:
                found[page_idx + 1] = list(dict.fromkeys(pairs))
    finally:
        doc.close()
    return found


def _repair_page_superscripts(text: str, pairs: List[Tuple[str, str]]) -> str:
    """Restore broken scientific powers confirmed by PyMuPDF superscript spans."""
    for base, exp in pairs:
        text = re.sub(rf"\b{re.escape(base)}\s+{re.escape(exp)}\b", f"{base}^{exp}", text)
    return text


# --- PDF Loading Helpers ---
def load_pdf_file(
    file_path: Union[str, Path],
    doc_title: Optional[str] = None,
) -> List[Document]:
    """Extract per-page Markdown Documents with source, doc_title, and page metadata."""
    target_path = Path(file_path)
    docs: List[Document] = []

    try:
        superscripts_by_page = _detect_numeric_superscripts(target_path)
        page_data_list = pymupdf4llm.to_markdown(
            doc=str(target_path),
            page_chunks=True,
        )

        for page_idx, page_data in enumerate(page_data_list):
            raw_text = page_data.get("text", "")
            page_number = (
                (page_data.get("metadata") or {}).get("page")
                or page_data.get("page")
                or (page_idx + 1)
            )
            text = clean_markdown_artifacts(raw_text, page_number=page_number)

            if page_number in superscripts_by_page:
                text = _repair_page_superscripts(text, superscripts_by_page[page_number])

            if text.strip():
                meta = {
                    "source": str(target_path.name),
                    "page": page_number,
                }
                if doc_title:
                    meta["doc_title"] = doc_title
                docs.append(Document(page_content=text, metadata=meta))
        return docs
    except Exception as exc:
        logger.error("Error reading PDF file %s: %s", target_path.name, exc)
        raise exc


def load_all_pdfs(
    data_dir: Union[str, Path],
    doc_title_map: Optional[Dict[str, str]] = None,
) -> List[Document]:
    """Scan a directory and load all readable PDF files into Document objects."""
    target_dir = Path(data_dir)
    all_docs: List[Document] = []
    successful_files: List[str] = []
    failed_files: List[str] = []

    if not target_dir.exists() or not target_dir.is_dir():
        logger.warning("Data directory does not exist or is not a directory: %s", target_dir)
        return all_docs

    pdf_files = sorted(target_dir.glob("*.pdf"))
    if not pdf_files:
        logger.warning("No PDF files found in directory: %s", target_dir)
        return all_docs

    title_map = doc_title_map or {}
    for pdf_path in pdf_files:
        try:
            docs = load_pdf_file(pdf_path, doc_title=title_map.get(pdf_path.name))
            all_docs.extend(docs)
            successful_files.append(pdf_path.name)
            logger.info("Loaded %d page(s) from %s", len(docs), pdf_path.name)
        except Exception as exc:
            failed_files.append(pdf_path.name)
            logger.error("Skipping corrupt or unreadable file %s: %s", pdf_path.name, exc)

    logger.info(
        "PDF ingestion completed: %d succeeded, %d failed out of %d total files.",
        len(successful_files),
        len(failed_files),
        len(pdf_files),
    )
    return all_docs
