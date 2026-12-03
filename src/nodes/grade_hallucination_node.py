"""Whole-answer hallucination verifier powered by ModernBERT-large-nli with sliding 8K windows."""

import asyncio
import logging
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

import torch
from langchain_core.documents import Document
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config.settings import (
    NLI_CONTRA_THRESHOLD,
    NLI_ENTAIL_THRESHOLD,
    NLI_MAX_LENGTH,
    NLI_MODEL_NAME,
    RETRIEVAL_REFLECTION_MAX_RETRY,
)
from src.chains.models import GradeHallucinations
from src.state.state import GraphState

logger = logging.getLogger(__name__)

# --- Singleton Model State & Heuristic Patterns ---
_MODEL_LOCK = threading.Lock()
_NLI_TOKENIZER: Any = None
_NLI_MODEL: Any = None
_NLI_DEVICE: str = "cpu"

_REFUSAL_REGEXES: Tuple[re.Pattern, ...] = (
    re.compile(r"(?:context|provided\s+(?:documents?|text|information|sources?)|knowledge\s+base)\s+(?:does|do)\s+not\s+(?:contain|provide|specify|mention|include|address|cover)", re.IGNORECASE),
    re.compile(r"not\s+(?:directly\s+)?mentioned\s+in\s+the\s+provided", re.IGNORECASE),
    re.compile(r"cannot\s+confirm\s+or\s+deny", re.IGNORECASE),
    re.compile(r"could\s+not\s+find\s+any\s+relevant\s+documents", re.IGNORECASE),
    re.compile(r"verified\s+answer\s+could\s+not\s+be\s+generated", re.IGNORECASE),
)

_FACTUAL_PIVOT_CUES: Tuple[str, ...] = (
    "in fact",
    "according to",
    "however",
    "whereas",
    "instead,",
    "pursuant to",
    "under ",
    "nevertheless",
    "actually,",
    "the context states",
    "the document states",
)
_FACTUAL_PIVOT_REGEX = re.compile(r",?\s*\bbut\b", re.IGNORECASE)

_MISSING_CONTEXT_PATTERNS: Tuple[str, ...] = (
    "does not contain",
    "do not contain",
    "does not provide",
    "do not provide",
    "not mentioned in the provided",
    "not directly mentioned",
    "no information about",
    "does not specify",
    "cannot confirm or deny",
    "knowledge base lacks",
)


# --- Model Loading & Refusal Heuristics ---
def _select_device() -> str:
    """Select the preferred accelerator device (MPS, CUDA, or CPU fallback)."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _get_nli_model() -> Tuple[Any, Any, str]:
    """Thread-safe lazy singleton loader for ModernBERT-large-nli."""
    global _NLI_TOKENIZER, _NLI_MODEL, _NLI_DEVICE

    if _NLI_MODEL is not None and _NLI_TOKENIZER is not None:
        return _NLI_TOKENIZER, _NLI_MODEL, _NLI_DEVICE

    with _MODEL_LOCK:
        if _NLI_MODEL is not None and _NLI_TOKENIZER is not None:
            return _NLI_TOKENIZER, _NLI_MODEL, _NLI_DEVICE

        try:
            tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_NAME, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME, local_files_only=True)
        except OSError:
            tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_NAME)
            model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME)

        device = _select_device()
        try:
            model.to(device)
            model.eval()
        except Exception as exc:
            logger.warning("Failed to move %s to %s (%s); falling back to CPU.", NLI_MODEL_NAME, device, exc)
            device = "cpu"
            model.to("cpu")
            model.eval()

        _NLI_TOKENIZER = tokenizer
        _NLI_MODEL = model
        _NLI_DEVICE = device
        logger.info("Loaded NLI hallucination model %s on device=%s.", NLI_MODEL_NAME, _NLI_DEVICE)
        return _NLI_TOKENIZER, _NLI_MODEL, _NLI_DEVICE


def _detect_clean_refusal(generation: str) -> bool:
    """Return True if the response is a clean refusal with no positive factual claims."""
    stripped = (generation or "").strip()
    if not (0 < len(stripped) <= 280):
        return False
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", stripped) if s.strip()]
    if not (1 <= len(sentences) <= 2):
        return False

    low = stripped.lower()
    if not any(rx.search(low) for rx in _REFUSAL_REGEXES):
        return False
    if any(cue in low for cue in _FACTUAL_PIVOT_CUES) or _FACTUAL_PIVOT_REGEX.search(low):
        return False

    for sent in sentences:
        sent_low = sent.lower()
        if not any(rx.search(sent_low) for rx in _REFUSAL_REGEXES):
            return False
        if re.search(r"(?:,\s*and\s+|;\s+).*\b(?:must|shall|requires?|prohibits?|\d)", sent, re.IGNORECASE):
            return False
        if re.search(r"\b\d+(?:[.,/%]\d+)*\b|§", sent):
            without_neg_span = re.sub(
                r"(?:(?:does|do)\s+not\s+(?:contain|mention|specify|provide|include|address|cover)"
                r"|not\s+(?:directly\s+)?mentioned\s+in\s+the\s+provided"
                r"|cannot\s+confirm\s+or\s+deny)\b[^.;]*",
                "",
                sent,
                flags=re.IGNORECASE,
            )
            if re.search(r"\b\d+(?:[.,/%]\d+)*\b|§", without_neg_span):
                return False

    return True


def _detect_missing_context_claim(generation: str) -> bool:
    """Detect whether the draft response reports missing context or statutory provisions."""
    low = (generation or "").strip().lower()
    return any(pat in low for pat in _MISSING_CONTEXT_PATTERNS)


# --- Document Formatting & Sliding-Window NLI Scoring ---
def _format_documents(documents: List[Document]) -> List[str]:
    """Format documents into Passage blocks with optional doc_title headers."""
    formatted: List[str] = []
    for doc in documents:
        content = (doc.page_content or "").strip()
        if not content:
            continue
        doc_title = str((doc.metadata or {}).get("doc_title") or "").strip()
        block = f"[Document: {doc_title}]\n{content}" if doc_title else content
        formatted.append(block)
    return [f"Passage [{idx + 1}]: {block}" for idx, block in enumerate(formatted)]


def _split_oversized_passage(
    tokenizer: Any,
    text: str,
    max_tokens: int,
    overlap_tokens: int = 96,
) -> List[str]:
    """Split a single passage exceeding the NLI budget into overlapping token slices."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_tokens:
        return [text]
    stride = max(64, max_tokens - overlap_tokens)
    pieces: List[str] = []
    for start in range(0, len(ids), stride):
        piece_ids = ids[start : start + max_tokens]
        pieces.append(tokenizer.decode(piece_ids, skip_special_tokens=True))
        if start + max_tokens >= len(ids):
            break
    return pieces


def _build_nli_windows(
    passages: List[str],
    hypothesis: str,
    tokenizer: Any,
    max_length: int = NLI_MAX_LENGTH,
    overlap_docs: int = 1,
) -> Tuple[List[str], int]:
    """Pack passages into a single 8K window or overlapping NLI windows when overflowing."""
    full_premise = "\n\n".join(passages)
    premise_tokens = len(tokenizer(full_premise, add_special_tokens=False)["input_ids"])
    hyp_tokens = len(tokenizer(hypothesis, add_special_tokens=False)["input_ids"])
    total_tokens = premise_tokens + hyp_tokens + 4

    if total_tokens <= max_length:
        return [full_premise], total_tokens

    passage_budget = max(128, max_length - hyp_tokens - 16)
    normalized: List[str] = []
    for p in passages:
        normalized.extend(
            _split_oversized_passage(tokenizer, p, max_tokens=max(128, passage_budget - 32))
        )

    piece_lens = [len(tokenizer(piece, add_special_tokens=False)["input_ids"]) + 2 for piece in normalized]
    windows: List[str] = []
    n = len(normalized)
    idx = 0

    while idx < n:
        win_pieces: List[str] = []
        used = 0
        j = idx
        while j < n:
            cost = piece_lens[j]
            if win_pieces and used + cost > passage_budget:
                break
            win_pieces.append(normalized[j])
            used += cost
            j += 1
        windows.append("\n\n".join(win_pieces))
        if j >= n:
            break
        step = max(1, (j - idx) - overlap_docs)
        idx += step

    return windows, total_tokens


def _score_nli_windows(
    passages: List[str],
    hypothesis: str,
) -> Tuple[float, float, float, int, int]:
    """Return (entailment, neutral, contradiction, window_count, total_tokens) from ModernBERT-large-nli."""
    global _NLI_DEVICE
    tokenizer, model, device = _get_nli_model()
    windows, total_tokens = _build_nli_windows(passages, hypothesis, tokenizer, max_length=NLI_MAX_LENGTH)

    triplets: List[Tuple[float, float, float]] = []
    for win_premise in windows:
        encoded = tokenizer(
            win_premise,
            hypothesis,
            truncation="only_first",
            max_length=NLI_MAX_LENGTH,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in encoded.items() if k in ("input_ids", "attention_mask")}
        try:
            with torch.inference_mode():
                logits = model(**inputs).logits
        except Exception as exc:
            if _NLI_DEVICE != "cpu":
                logger.warning("NLI inference on %s failed (%s); falling back to CPU.", _NLI_DEVICE, exc)
                _NLI_DEVICE = "cpu"
                device = "cpu"
                model.to("cpu")
                model.eval()
                inputs = {k: v.to("cpu") for k, v in encoded.items() if k in ("input_ids", "attention_mask")}
                with torch.inference_mode():
                    logits = model(**inputs).logits
            else:
                raise

        squeezed = logits[0] if logits.dim() == 2 else logits.squeeze(0)
        probs = torch.softmax(squeezed, dim=-1).detach().cpu().tolist()
        triplets.append((float(probs[0]), float(probs[1]), float(probs[2])))

    p_entail = max(t[0] for t in triplets)
    p_contra = max(t[2] for t in triplets)
    p_neutral = max(0.0, 1.0 - p_entail - p_contra)
    return p_entail, p_neutral, p_contra, len(windows), total_tokens


_LEADING_POLARITY_RE = re.compile(r"^(?:no|yes)[.,!]\s+", re.IGNORECASE)
_MD_HEADING_PREFIX_RE = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_MD_BULLET_PREFIX_RE = re.compile(r"^\s*[-*•]\s+", re.MULTILINE)
_MD_EMPHASIS_RE = re.compile(r"\*\*([^*\n]+)\*\*|__([^_\n]+)__")
_SECTION_MIN_CHARS = 60
_SECTION_MIN_ENTAIL_FLOOR = 0.25
_MAX_NLI_SECTIONS = 6


def _normalize_hypothesis_for_nli(text: str) -> str:
    """Strip Markdown syntax and standalone leading polarity tokens before NLI verification.

    Because NLI receives (context, answer) without the user question, a standalone leading
    'No.' / 'Yes.' on a false-premise correction can trigger false contradiction against
    verbatim affirmative context when followed by a substantive factual statement.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    cleaned = _MD_HEADING_PREFIX_RE.sub("", cleaned)
    cleaned = _MD_BULLET_PREFIX_RE.sub("", cleaned)
    cleaned = _MD_EMPHASIS_RE.sub(lambda m: m.group(1) or m.group(2) or "", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    match = _LEADING_POLARITY_RE.match(cleaned)
    if match:
        remainder = cleaned[match.end() :].strip()
        if len(remainder) >= 40:
            cleaned = remainder
    return cleaned


def _split_nli_sections(raw_generation: str) -> List[str]:
    """Split a long multi-section response into coarse normalized blocks for NLI fallback."""
    text = (raw_generation or "").strip()
    if not text:
        return []

    # Prefer explicit Markdown heading sections when present; otherwise split on blank lines.
    if re.search(r"(?m)^#{2,4}\s+", text):
        raw_parts = re.split(r"(?m)(?=^#{2,4}\s+)", text)
    else:
        raw_parts = re.split(r"\n\s*\n", text)

    sections: List[str] = []
    for part in raw_parts:
        norm = _normalize_hypothesis_for_nli(part)
        if not norm:
            continue
        if sections and len(norm) < _SECTION_MIN_CHARS:
            sections[-1] = f"{sections[-1]}\n{norm}"
        else:
            sections.append(norm)

    if len(sections) > _MAX_NLI_SECTIONS:
        merged = sections[: _MAX_NLI_SECTIONS - 1]
        merged.append("\n".join(sections[_MAX_NLI_SECTIONS - 1 :]))
        sections = merged

    return [s for s in sections if len(s) >= _SECTION_MIN_CHARS]


def _evaluate_with_nli(
    documents: List[Document],
    generation: str,
    question: str = "",
) -> Tuple[GradeHallucinations, float, Dict[str, Any]]:
    """Run whole-context / 8K sliding-window factual consistency verification using ModernBERT-large-nli."""
    del question  # Unused by the NLI premise/hypothesis interface; retained for signature compatibility
    is_refusal = _detect_clean_refusal(generation)
    passages = _format_documents(documents)

    if not passages:
        return (
            GradeHallucinations(
                is_refusal=is_refusal,
                reasoning="No context documents available for NLI verification.",
                verdict="grounded" if is_refusal else "hallucinated",
            ),
            0.0,
            {
                "nli_entailment": 0.0,
                "nli_neutral": 0.0,
                "nli_contradiction": 0.0,
                "window_count": 0,
                "total_tokens": 0,
            },
        )

    if is_refusal:
        return (
            GradeHallucinations(
                is_refusal=True,
                reasoning="Clean refusal - no unsupported factual claims.",
                verdict="grounded",
            ),
            1.0,
            {
                "nli_entailment": 1.0,
                "nli_neutral": 0.0,
                "nli_contradiction": 0.0,
                "window_count": 0,
                "total_tokens": 0,
            },
        )

    normalized_hyp = _normalize_hypothesis_for_nli(generation)
    p_entail, p_neutral, p_contra, window_count, total_tokens = _score_nli_windows(
        passages,
        normalized_hyp,
    )
    is_grounded = (p_contra < NLI_CONTRA_THRESHOLD) and (p_entail >= NLI_ENTAIL_THRESHOLD)
    section_fallback_used = False
    section_count = 0

    # Length-dilution fallback: when a long multi-section answer has low contradiction
    # but diluted whole-answer entailment, verify each section independently.
    if not is_grounded and p_contra < NLI_CONTRA_THRESHOLD:
        sections = _split_nli_sections(generation)
        if len(sections) >= 2:
            section_fallback_used = True
            section_count = len(sections)
            sec_scores = [_score_nli_windows(passages, sec) for sec in sections]
            sec_entails = [s[0] for s in sec_scores]
            sec_contras = [s[2] for s in sec_scores]
            mean_sec_entail = sum(sec_entails) / len(sec_entails)
            min_sec_entail = min(sec_entails)
            max_sec_contra = max(sec_contras)

            if (
                max_sec_contra < NLI_CONTRA_THRESHOLD
                and mean_sec_entail >= NLI_ENTAIL_THRESHOLD
                and min_sec_entail >= _SECTION_MIN_ENTAIL_FLOOR
            ):
                is_grounded = True
                p_entail = mean_sec_entail
                p_contra = max_sec_contra
                p_neutral = max(0.0, 1.0 - p_entail - p_contra)

    verdict = "grounded" if is_grounded else "hallucinated"
    fallback_note = f", section_fallback={section_count}" if section_fallback_used else ""
    reasoning = (
        f"ModernBERT-large-nli entailment={p_entail:.4f}, neutral={p_neutral:.4f}, "
        f"contradiction={p_contra:.4f} (windows={window_count}, tokens={total_tokens}{fallback_note}, "
        f"thresholds contra<{NLI_CONTRA_THRESHOLD:.2f}, entail>={NLI_ENTAIL_THRESHOLD:.2f})."
    )
    meta = {
        "nli_entailment": round(p_entail, 4),
        "nli_neutral": round(p_neutral, 4),
        "nli_contradiction": round(p_contra, 4),
        "window_count": window_count,
        "total_tokens": total_tokens,
        "section_fallback_used": section_fallback_used,
        "section_count": section_count,
    }

    return (
        GradeHallucinations(
            is_refusal=False,
            reasoning=reasoning,
            verdict=verdict,
        ),
        p_entail,
        meta,
    )


# Backward-compatible alias imported by legacy comparison scripts
_evaluate_with_hhem = _evaluate_with_nli


# --- Graph Node ---
async def grade_hallucination_node(state: GraphState) -> Dict[str, Any]:
    """Verify whether the generated answer is grounded in retrieved evidence using ModernBERT-large-nli."""
    logger.info("Executing async ModernBERT-large-nli hallucination verification...")

    generation: str = state.get("generation") or ""
    documents: List[Document] = state.get("documents", [])
    question: str = state.get("question") or ""
    current_retry_count: int = state.get("generation_hallucination_retry_count", 0)
    reflection_retry_count: int = state.get("retrieval_reflection_retry_count", 0)
    is_multi_part: bool = bool(
        state.get("is_multi_part", False) or len(state.get("sub_queries") or []) > 1
    )

    if not generation.strip():
        logger.warning("Empty generation received in hallucination grader.")
        return {
            "has_hallucination": True,
            "needs_additional_retrieval": False,
            "generation_hallucination_retry_count": current_retry_count + 1,
            "hallucination_reasoning": "Empty generation.",
            "audit_logs": [
                {
                    "node": "grade_hallucination_node",
                    "has_hallucination": True,
                    "needs_additional_retrieval": False,
                    "nli_score": 0.0,
                    "hhem_score": 0.0,
                    "contra_threshold": NLI_CONTRA_THRESHOLD,
                    "entail_threshold": NLI_ENTAIL_THRESHOLD,
                    "reasoning": "Empty generation.",
                    "success": False,
                }
            ],
        }

    # Trigger reflective re-retrieval on multi-part answers when missing context is reported
    if (
        _detect_missing_context_claim(generation)
        and is_multi_part
        and len(documents) > 0
        and reflection_retry_count < RETRIEVAL_REFLECTION_MAX_RETRY
    ):
        logger.info(
            "Missing context claim detected in multi-part answer (reflection_retry=%d/%d). Triggering additional retrieval.",
            reflection_retry_count,
            RETRIEVAL_REFLECTION_MAX_RETRY,
        )
        return {
            "has_hallucination": False,
            "needs_additional_retrieval": True,
            "audit_logs": [
                {
                    "node": "grade_hallucination_node",
                    "has_hallucination": False,
                    "needs_additional_retrieval": True,
                    "reasoning": "Missing context claim detected in multi-part response; routing to reflective re-retrieval.",
                    "success": True,
                }
            ],
        }

    result, nli_score, meta = await asyncio.to_thread(
        _evaluate_with_nli, documents, generation, question
    )

    has_hallucination: bool = result.verdict == "hallucinated" and not result.is_refusal

    logger.info(
        "ModernBERT-large-nli check completed | Entail: %.4f | Contra: %.4f | Windows: %d | Is Refusal: %s | Has Hallucination: %s",
        meta["nli_entailment"],
        meta["nli_contradiction"],
        meta["window_count"],
        result.is_refusal,
        has_hallucination,
    )

    log_entry: Dict[str, Any] = {
        "node": "grade_hallucination_node",
        "has_hallucination": has_hallucination,
        "needs_additional_retrieval": False,
        "nli_score": round(nli_score, 4),
        "nli_entailment": meta["nli_entailment"],
        "nli_neutral": meta["nli_neutral"],
        "nli_contradiction": meta["nli_contradiction"],
        "hhem_score": round(nli_score, 4),
        "contra_threshold": NLI_CONTRA_THRESHOLD,
        "entail_threshold": NLI_ENTAIL_THRESHOLD,
        "window_count": meta["window_count"],
        "is_refusal": result.is_refusal,
        "reasoning": result.reasoning,
        "success": True,
    }

    return {
        "has_hallucination": has_hallucination,
        "needs_additional_retrieval": False,
        "generation_hallucination_retry_count": current_retry_count + 1 if has_hallucination else current_retry_count,
        "hallucination_reasoning": result.reasoning if has_hallucination else None,
        "audit_logs": [log_entry],
    }
