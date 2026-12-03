"""Offline unit tests for conditional graph routing, clean-refusal heuristics, and NLI grading."""

import asyncio
import json
import math
import types
from typing import Any, Dict, List

import pymupdf
import pytest
import torch
from langchain_core.documents import Document

from config import settings
from src.chains import llama_client
from src.chains.models import MissingContextPlan, QueryPlan
from src.edges.routing import (
    route_after_hallucination,
    route_after_reflection,
    route_after_retrieval,
)
from src.indexing.catalog import (
    build_catalog_from_pdfs,
    load_catalog,
    match_catalog_sources,
    save_catalog,
)
from src.indexing.loader import clean_markdown_artifacts
from src.indexing.sparse import (
    build_document_sparse_vector,
    build_query_sparse_vector,
    compute_corpus_avgdl,
    hash_token,
    tokenize_for_bm25,
)
from src.indexing.splitter import chunk_documents
from src.nodes import decompose_query_node as dec_mod
from src.nodes import generate_node as gen_mod
from src.nodes import grade_hallucination_node as gh_mod
from src.nodes import grade_retrieval_node as gr_mod
from src.nodes import reflect_missing_context_node as refl_mod
from src.nodes import retrieve_node as ret_mod
from src.nodes.fallback_node import fallback_node
from src.nodes.grade_hallucination_node import (
    _detect_clean_refusal,
    _evaluate_with_nli,
    grade_hallucination_node,
)
from src.nodes.reflect_missing_context_node import reflect_missing_context_node
from src.nodes.transform_query_node import _clean_rewritten_query
from src.state.state import GraphState


# --- Retrieval Routing Tests ---
def test_route_after_retrieval_success():
    """Verify routing to generate_node when retrieval meets relevance threshold."""
    mock_state: GraphState = {
        "original_question": "test",
        "question": "test",
        "is_relevant": True,
        "documents": [],
        "sources": [],
        "generation": None,
        "has_hallucination": None,
        "query_rewrite_retry_count": 1,
        "generation_hallucination_retry_count": 0,
        "hallucination_reasoning": None,
        "audit_logs": [],
    }
    assert route_after_retrieval(mock_state) == "generate_node"


def test_route_after_retrieval_failure():
    """Verify routing to fallback_node when retrieval fails after rewrite retry budget."""
    mock_state: GraphState = {
        "original_question": "test",
        "question": "test",
        "is_relevant": False,
        "documents": [],
        "sources": [],
        "generation": None,
        "has_hallucination": None,
        "query_rewrite_retry_count": 1,
        "generation_hallucination_retry_count": 0,
        "hallucination_reasoning": None,
        "audit_logs": [],
    }
    assert route_after_retrieval(mock_state) == "fallback_node"


# --- Hallucination & Reflection Routing Tests ---
@pytest.mark.parametrize(
    "has_hallucination, retry_count, expected_route",
    [
        (False, 0, "__end__"),
        (True, 0, "generate_node"),
        (True, 1, "generate_node"),
        (True, 2, "fallback_node"),
    ],
)
def test_route_after_hallucination_matrix(
    has_hallucination: bool, retry_count: int, expected_route: str
):
    """Verify hallucination retry progression up to fallback cap."""
    mock_state: GraphState = {
        "original_question": "test",
        "question": "test",
        "is_relevant": True,
        "documents": [],
        "sources": [],
        "generation": "sample response",
        "has_hallucination": has_hallucination,
        "query_rewrite_retry_count": 1,
        "generation_hallucination_retry_count": retry_count,
        "hallucination_reasoning": "detected" if has_hallucination else None,
        "audit_logs": [],
    }
    assert route_after_hallucination(mock_state) == expected_route


def test_route_after_hallucination_triggers_reflection():
    mock_state: GraphState = {
        "original_question": "Compare GDPR and KVKK",
        "question": "Compare GDPR and KVKK",
        "is_relevant": True,
        "documents": [],
        "sources": [],
        "generation": "The provided documents do not contain information about KVKK.",
        "has_hallucination": False,
        "needs_additional_retrieval": True,
        "retrieval_reflection_retry_count": 0,
        "query_rewrite_retry_count": 0,
        "generation_hallucination_retry_count": 0,
        "hallucination_reasoning": None,
        "audit_logs": [],
    }
    assert route_after_hallucination(mock_state) == "reflect_missing_context_node"


def test_route_after_hallucination_skips_reflection_after_max_retry():
    mock_state: GraphState = {
        "original_question": "Compare GDPR and KVKK",
        "question": "Compare GDPR and KVKK",
        "is_relevant": True,
        "documents": [],
        "sources": [],
        "generation": "The provided documents do not contain information about KVKK.",
        "has_hallucination": False,
        "needs_additional_retrieval": True,
        "retrieval_reflection_retry_count": 1,
        "query_rewrite_retry_count": 0,
        "generation_hallucination_retry_count": 0,
        "hallucination_reasoning": None,
        "audit_logs": [],
    }
    assert route_after_hallucination(mock_state) == "__end__"


# --- Clean Refusal & NLI Verification Tests ---
def test_clean_refusal_detection():
    assert _detect_clean_refusal("The context does not provide information about this topic.")
    assert _detect_clean_refusal(
        "The provided context does not contain Article 99(6) or any specific details. "
        "Therefore, I cannot confirm or deny the statement based on the given information."
    )
    assert not _detect_clean_refusal(
        "The context does not mention X, however, based on the provided documents, the ceiling is 20M EUR."
    )
    assert not _detect_clean_refusal(
        "Under GDPR Article 33, the controller must notify the supervisory authority within 72 hours."
    )


def test_nli_evaluation_verdicts_and_refusal_skip(monkeypatch):
    docs = [Document(page_content="Controllers must notify breaches within 72 hours.", metadata={"doc_title": "GDPR"})]

    # 1. Grounded verdict (high entailment, low contradiction)
    monkeypatch.setattr(gh_mod, "_score_nli_windows", lambda passages, hyp: (0.91, 0.07, 0.02, 1, 120))
    res_ok, score_ok, meta_ok = _evaluate_with_nli(docs, "Breaches must be reported within 72 hours.")
    assert res_ok.verdict == "grounded"
    assert not res_ok.is_refusal
    assert score_ok == pytest.approx(0.91)
    assert meta_ok["window_count"] == 1

    # 2. High contradiction -> hallucinated even if entailment not near zero
    monkeypatch.setattr(gh_mod, "_score_nli_windows", lambda passages, hyp: (0.45, 0.15, 0.40, 1, 120))
    res_contra, _, _ = _evaluate_with_nli(docs, "Breaches must be reported within 24 hours.")
    assert res_contra.verdict == "hallucinated"

    # 3. Low entailment -> hallucinated
    monkeypatch.setattr(gh_mod, "_score_nli_windows", lambda passages, hyp: (0.20, 0.75, 0.05, 1, 120))
    res_low_e, _, _ = _evaluate_with_nli(docs, "Unverified external rule applies.")
    assert res_low_e.verdict == "hallucinated"

    # 4. Clean refusal skips model inference completely
    def _fail_if_called(*args, **kwargs):
        raise AssertionError("_score_nli_windows should not run on clean refusal")

    monkeypatch.setattr(gh_mod, "_score_nli_windows", _fail_if_called)
    res_ref, score_ref, _ = _evaluate_with_nli(
        docs, "The provided context does not contain specific details, so I cannot confirm or deny."
    )
    assert res_ref.verdict == "grounded"
    assert res_ref.is_refusal
    assert score_ref == pytest.approx(1.0)


def test_grade_hallucination_node_async_flow(monkeypatch):
    docs = [Document(page_content="GDPR Art 33: 72 hours.", metadata={"source": "gdpr.pdf"})]
    base_state: GraphState = {
        "original_question": "Notification deadline?",
        "question": "Notification deadline?",
        "is_relevant": True,
        "documents": docs,
        "sources": [],
        "generation": "Notification is within 72 hours.",
        "has_hallucination": None,
        "query_rewrite_retry_count": 0,
        "generation_hallucination_retry_count": 0,
        "hallucination_reasoning": None,
        "audit_logs": [],
        "is_multi_part": False,
        "sub_queries": [],
        "retrieval_reflection_retry_count": 0,
    }

    # Pass case
    monkeypatch.setattr(gh_mod, "_score_nli_windows", lambda passages, hyp: (0.88, 0.10, 0.02, 1, 80))
    out_ok = asyncio.run(grade_hallucination_node(base_state))
    assert out_ok["has_hallucination"] is False
    assert out_ok["generation_hallucination_retry_count"] == 0
    assert out_ok["hallucination_reasoning"] is None
    assert out_ok["audit_logs"][0]["nli_entailment"] == pytest.approx(0.88)

    # Hallucination increment + reasoning
    monkeypatch.setattr(gh_mod, "_score_nli_windows", lambda passages, hyp: (0.05, 0.05, 0.90, 1, 80))
    out_bad = asyncio.run(grade_hallucination_node({**base_state, "generation": "Notification is within 24 hours."}))
    assert out_bad["has_hallucination"] is True
    assert out_bad["generation_hallucination_retry_count"] == 1
    assert "ModernBERT-large-nli" in out_bad["hallucination_reasoning"]

    # Empty generation
    out_empty = asyncio.run(grade_hallucination_node({**base_state, "generation": "   "}))
    assert out_empty["has_hallucination"] is True
    assert out_empty["generation_hallucination_retry_count"] == 1

    # Multi-part missing context -> reflective retrieval
    multi_state = {
        **base_state,
        "is_multi_part": True,
        "sub_queries": ["Part 1 GDPR", "Part 2 KVKK"],
        "generation": "GDPR specifies 72 hours, however the context does not contain KVKK details.",
    }
    out_refl = asyncio.run(grade_hallucination_node(multi_state))
    assert out_refl["needs_additional_retrieval"] is True
    assert out_refl["has_hallucination"] is False


def test_route_after_reflection_and_empty_defense(monkeypatch):
    """Verify intentional empty reflector output skips re-retrieval while exceptions keep fallback."""
    assert route_after_reflection({"reflection_skip_retrieval": False}) == "retrieve_node"
    assert route_after_reflection({"reflection_skip_retrieval": True}) == "grade_hallucination_node"

    docs = [Document(page_content="AI Act Art 85 text.", metadata={"chunk_id": "c1"})]
    base_state: GraphState = {
        "original_question": "Compare AI Act Art 85 and KVKK Art 13-14",
        "question": "Compare AI Act Art 85 and KVKK Art 13-14",
        "is_relevant": True,
        "documents": docs,
        "sources": [],
        "generation": "AI Act Art 85 does not specify a prior application; KVKK requires prior application.",
        "has_hallucination": False,
        "query_rewrite_retry_count": 0,
        "generation_hallucination_retry_count": 0,
        "hallucination_reasoning": None,
        "audit_logs": [],
        "is_multi_part": True,
        "sub_queries": ["AI Act Art 85", "KVKK Art 13-14"],
        "retrieval_reflection_retry_count": 0,
    }

    async def _empty_reflector(*args, **kwargs):
        return MissingContextPlan(missing_sub_queries=[])

    monkeypatch.setattr(refl_mod, "_invoke_reflector", _empty_reflector)
    out_skip = asyncio.run(reflect_missing_context_node(base_state))
    assert out_skip["reflection_skip_retrieval"] is True
    assert out_skip["retrieval_reflection_retry_count"] == 1
    assert out_skip["retained_documents"] == []
    assert out_skip["audit_logs"][0]["skip_retrieval"] is True

    async def _nonempty_reflector(*args, **kwargs):
        return MissingContextPlan(missing_sub_queries=["HIPAA Privacy Rule § 164.520 Notice of Privacy Practices"])

    monkeypatch.setattr(refl_mod, "_invoke_reflector", _nonempty_reflector)
    out_rescue = asyncio.run(reflect_missing_context_node(base_state))
    assert out_rescue["reflection_skip_retrieval"] is False
    assert out_rescue["sub_queries"] == ["HIPAA Privacy Rule § 164.520 Notice of Privacy Practices"]
    assert len(out_rescue["retained_documents"]) == 1

    async def _broken_reflector(*args, **kwargs):
        raise RuntimeError("backend down")

    monkeypatch.setattr(refl_mod, "_invoke_reflector", _broken_reflector)
    out_err = asyncio.run(reflect_missing_context_node(base_state))
    assert out_err["reflection_skip_retrieval"] is False
    assert out_err["sub_queries"] == [base_state["original_question"]]


def test_generate_node_llama_server_dispatch_and_lora_selector(monkeypatch):
    """Verify Adapter 4 (id=3) LoRA isolation selector and generate_node backend dispatch."""
    selector = llama_client._build_lora_selector(3, [0, 1, 2, 3])
    assert selector == [
        {"id": 0, "scale": 0.0},
        {"id": 1, "scale": 0.0},
        {"id": 2, "scale": 0.0},
        {"id": 3, "scale": 1.0},
    ]

    captured = {}

    async def _fake_lora_gen(context: str, question: str, retry_notes: str = "", max_tokens: int = 1024) -> str:
        captured["context"] = context
        captured["question"] = question
        captured["retry_notes"] = retry_notes
        return "Under GDPR Article 33(1), notification is within 72 hours."

    monkeypatch.setattr(settings, "GENERATOR_BACKEND", "llama_server")
    monkeypatch.setattr(gen_mod, "invoke_generator_lora", _fake_lora_gen)

    docs = [Document(page_content="Art 33(1): 72 hours.", metadata={"source": "gdpr.pdf"})]
    state: GraphState = {
        "original_question": "Notification deadline?",
        "question": "Notification deadline?",
        "is_relevant": True,
        "documents": docs,
        "sources": [],
        "generation": None,
        "has_hallucination": None,
        "query_rewrite_retry_count": 0,
        "generation_hallucination_retry_count": 0,
        "hallucination_reasoning": "prior contradiction",
        "audit_logs": [],
    }
    out = asyncio.run(gen_mod.generate_node(state))
    assert out["generation"] == "Under GDPR Article 33(1), notification is within 72 hours."
    assert out["hallucination_reasoning"] is None
    assert out["audit_logs"][0]["backend"] == "llama_server"
    assert out["audit_logs"][0]["used_retry_notes"] is True
    assert "<retry_notes>" in captured["retry_notes"]
    assert "Document [1] (Source: gdpr.pdf):" in captured["context"]


def test_order_documents_for_context_restores_reading_order():
    """Verify chunks are grouped by top-scoring source and sorted by page order within each source."""
    from src.nodes.generate_node import _order_documents_for_context

    docs = [
        Document(page_content="docB p61", metadata={"source": "doc_b.pdf", "page": 61, "rerank_score": 0.92}),
        Document(page_content="docA p83", metadata={"source": "doc_a.pdf", "page": 83, "rerank_score": 0.99}),
        Document(page_content="docA p82", metadata={"source": "doc_a.pdf", "page": 82, "rerank_score": 0.75}),
        Document(page_content="docB p60", metadata={"source": "doc_b.pdf", "page": 60, "rerank_score": 0.80}),
    ]
    ordered = _order_documents_for_context(docs)
    assert [d.page_content for d in ordered] == ["docA p82", "docA p83", "docB p60", "docB p61"]


def test_nli_hypothesis_normalization_and_section_fallback(monkeypatch):
    """Verify leading polarity stripping, markdown cleanup, and strict section-level NLI fallback."""
    from src.nodes.grade_hallucination_node import _normalize_hypothesis_for_nli

    # Leading 'No.' stripped only when followed by substantive proposition (>=40 chars)
    norm = _normalize_hypothesis_for_nli(
        "No. **Article 35(2)** prohibits imposing a second administrative fine for the exact same conduct."
    )
    assert not norm.startswith("No.")
    assert norm.startswith("Article 35(2) prohibits")

    # Short bare polarity preserved
    assert _normalize_hypothesis_for_nli("No.") == "No."
    assert _normalize_hypothesis_for_nli("Yes, that is right.") == "Yes, that is right."

    docs = [Document(page_content="Section A rule. Section B rule.", metadata={"source": "a.pdf"})]
    multi_section_answer = (
        "### Section A\n- Section A establishes mandatory reporting within 72 hours for qualifying incidents.\n\n"
        "### Section B\n- Section B clarifies that non-monetary enforcement measures remain available to authorities."
    )

    # Whole-answer diluted (low contra, low entail) -> sections both strongly supported -> grounded
    calls = []

    def _mock_section_pass(passages, hyp):
        calls.append(hyp)
        if len(calls) == 1:
            return (0.22, 0.77, 0.01, 1, 500)
        return (0.78, 0.20, 0.02, 1, 300)

    monkeypatch.setattr(gh_mod, "_score_nli_windows", _mock_section_pass)
    res_pass, score_pass, meta_pass = _evaluate_with_nli(docs, multi_section_answer)
    assert res_pass.verdict == "grounded"
    assert meta_pass["section_fallback_used"] is True
    assert meta_pass["section_count"] == 2
    assert score_pass == pytest.approx(0.78)
    assert len(calls) == 3
    assert calls[1] == "Section A\nSection A establishes mandatory reporting within 72 hours for qualifying incidents."
    assert calls[2] == "Section B\nSection B clarifies that non-monetary enforcement measures remain available to authorities."

    # One bad/contradicting section MUST still fail section fallback
    calls.clear()

    def _mock_section_contra(passages, hyp):
        calls.append(hyp)
        if len(calls) == 1:
            return (0.22, 0.77, 0.01, 1, 500)
        if len(calls) == 2:
            return (0.85, 0.14, 0.01, 1, 300)
        return (0.10, 0.30, 0.60, 1, 300)

    monkeypatch.setattr(gh_mod, "_score_nli_windows", _mock_section_contra)
    res_fail, _, meta_fail = _evaluate_with_nli(docs, multi_section_answer)
    assert res_fail.verdict == "hallucinated"
    assert meta_fail["section_fallback_used"] is True
    assert len(calls) == 3
    assert calls[1] == "Section A\nSection A establishes mandatory reporting within 72 hours for qualifying incidents."
    assert calls[2] == "Section B\nSection B clarifies that non-monetary enforcement measures remain available to authorities."


# --- 1. 4-Adapter llama_client & generate_node ---
def test_four_adapter_llama_client_and_generate_node(monkeypatch):
    """Verify 4-adapter LoRA zeroing, optional overrides, retry-note injection, and backend audit logs."""
    monkeypatch.setattr(settings, "LLAMA_SERVER_LORA_IDS", "0,1,2,3")
    monkeypatch.setattr(settings, "GENERATOR_LORA_ID", 3)
    monkeypatch.setattr(settings, "LLAMA_GENERATOR_LORA_SCALE", 0.85)

    captured_payloads: List[Dict[str, Any]] = []

    class DummyResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self) -> bytes:
            return json.dumps({"choices": [{"message": {"content": "Grounded output."}}]}).encode("utf-8")

    def fake_urlopen(req, timeout=None):
        captured_payloads.append(json.loads(req.data.decode("utf-8")))
        return DummyResponse()

    monkeypatch.setattr(llama_client.urllib.request, "urlopen", fake_urlopen)

    out_default = asyncio.run(llama_client.invoke_generator_lora(context="ctx", question="q"))
    assert out_default == "Grounded output."
    assert captured_payloads[0]["lora"] == [
        {"id": 0, "scale": 0.0},
        {"id": 1, "scale": 0.0},
        {"id": 2, "scale": 0.0},
        {"id": 3, "scale": 0.85},
    ]

    out_override = asyncio.run(
        llama_client.invoke_generator_lora(context="ctx", question="q", lora_id=2, lora_scale=0.5)
    )
    assert out_override == "Grounded output."
    assert captured_payloads[1]["lora"] == [
        {"id": 0, "scale": 0.0},
        {"id": 1, "scale": 0.0},
        {"id": 2, "scale": 0.5},
        {"id": 3, "scale": 0.0},
    ]

    # _build_retry_notes injects concise hallucination_reasoning inside <retry_notes>
    assert gen_mod._build_retry_notes({"hallucination_reasoning": None}) == ""
    long_reason = "  Line one\n   Line two  " + ("z" * 320)
    notes = gen_mod._build_retry_notes({"hallucination_reasoning": long_reason})
    assert notes.startswith("<retry_notes>")
    assert notes.endswith("</retry_notes>")
    assert "- Verifier feedback: Line one Line two " in notes
    feedback_line = [ln for ln in notes.splitlines() if ln.startswith("- Verifier feedback: ")][0]
    assert len(feedback_line.removeprefix("- Verifier feedback: ")) == 280

    # generate_node audit fields for llama_server vs ollama
    docs = [Document(page_content="Evidence text.", metadata={"source": "doc.pdf"})]
    state: GraphState = {
        "original_question": "What does doc say?",
        "question": "What does doc say?",
        "documents": docs,
        "audit_logs": [],
    }

    async def fake_lora(*args, **kwargs):
        return "Server answer."

    def fail_ollama():
        raise AssertionError("Ollama chain should not be called in llama_server mode")

    monkeypatch.setattr(settings, "GENERATOR_BACKEND", "llama_server")
    monkeypatch.setattr(gen_mod, "invoke_generator_lora", fake_lora)
    monkeypatch.setattr(gen_mod, "create_generator_chain", fail_ollama)
    out_srv = asyncio.run(gen_mod.generate_node(state))
    assert out_srv["audit_logs"][0]["generator_lora_id"] == 3
    assert "generator_adapter_role" not in out_srv["audit_logs"][0]
    assert "generation_mode" not in out_srv["audit_logs"][0]

    async def fail_lora(*args, **kwargs):
        raise AssertionError("llama_server should not be called in ollama mode")

    class FakeChain:
        async def ainvoke(self, payload: Dict[str, Any]) -> str:
            return "Ollama answer."

    monkeypatch.setattr(settings, "GENERATOR_BACKEND", "ollama")
    monkeypatch.setattr(gen_mod, "invoke_generator_lora", fail_lora)
    monkeypatch.setattr(gen_mod, "create_generator_chain", lambda: FakeChain())
    out_oll = asyncio.run(gen_mod.generate_node(state))
    assert out_oll["audit_logs"][0]["generator_lora_id"] is None


# --- 2. Multi-window NLI max(contra) ---
def test_nli_multi_window_max_contradiction_catch(monkeypatch):
    """Verify _score_nli_windows takes max(contradiction) and max(entailment) across windows."""
    triplets = [
        (0.10, 0.05, 0.85),
        (0.85, 0.13, 0.02),
    ]
    call_idx = {"i": 0}

    def dummy_tokenizer(*args, **kwargs):
        return {
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.tensor([[1, 1]]),
        }

    def dummy_model(**inputs):
        p0, p1, p2 = triplets[call_idx["i"]]
        call_idx["i"] += 1
        logits = torch.tensor([[math.log(p0), math.log(p1), math.log(p2)]], dtype=torch.float32)
        return types.SimpleNamespace(logits=logits)

    dummy_model.to = lambda *args, **kwargs: dummy_model
    dummy_model.eval = lambda: None

    monkeypatch.setattr(gh_mod, "_get_nli_model", lambda: (dummy_tokenizer, dummy_model, "cpu"))
    monkeypatch.setattr(
        gh_mod,
        "_build_nli_windows",
        lambda passages, hypothesis, tokenizer, max_length=gh_mod.NLI_MAX_LENGTH: (["win1", "win2"], 4096),
    )

    p_entail, p_neutral, p_contra, window_count, total_tokens = gh_mod._score_nli_windows(
        ["Passage [1]: text", "Passage [2]: text"],
        "Sample hypothesis.",
    )
    assert p_contra == pytest.approx(0.85, abs=1e-5)
    assert p_entail == pytest.approx(0.85, abs=1e-5)
    assert p_neutral == pytest.approx(0.0, abs=1e-5)
    assert window_count == 2
    assert total_tokens == 4096


# --- 3. Refusal-Bypass Hardening ---
def test_refusal_bypass_hardening(monkeypatch):
    """Verify short pure refusals skip NLI while long, multi-sentence, or mixed claims run NLI."""
    docs = [Document(page_content="Section 5 specifies a limit of 25 units.", metadata={"source": "policy.pdf"})]
    nli_calls: List[str] = []

    def mock_score(passages, hyp):
        nli_calls.append(hyp)
        return (0.10, 0.10, 0.80, 1, 100)

    monkeypatch.setattr(gh_mod, "_score_nli_windows", mock_score)

    pure_refusal = (
        "The provided context does not contain Article 99(6) or any specific details. "
        "Therefore, I cannot confirm or deny the statement."
    )
    assert _detect_clean_refusal(pure_refusal) is True
    res_pure, _, _ = _evaluate_with_nli(docs, pure_refusal)
    assert res_pure.is_refusal is True
    assert res_pure.verdict == "grounded"
    assert len(nli_calls) == 0

    bypass_cases = [
        ("gt_280_chars", "The provided context does not contain any details about this request. " * 5),
        (
            "three_sentences",
            "The provided context does not contain X. It is not mentioned in the provided text. I cannot confirm or deny.",
        ),
        (
            "compound_obligation",
            "The context does not contain X, and the controller must delete all records.",
        ),
        (
            "leading_claim",
            "Section 5 sets 50 units, and the context does not contain Y.",
        ),
        (
            "two_sentence_mixed",
            "The context does not contain X. Under Section 5, the limit is 50 units.",
        ),
    ]
    for label, text in bypass_cases:
        nli_calls.clear()
        assert _detect_clean_refusal(text) is False, f"Expected refusal bypass rejection for {label}"
        res, _, _ = _evaluate_with_nli(docs, text)
        assert len(nli_calls) == 1, f"Expected _score_nli_windows invocation for {label}"
        assert res.is_refusal is False
        assert res.verdict == "hallucinated"


# --- 4. transform_query_node._clean_rewritten_query ---
def test_clean_rewritten_query_preserves_citations_and_unicode():
    """Verify parenthetical citations and Unicode survive while prefixes and trailing meta-notes strip."""
    assert (
        _clean_rewritten_query("Rewritten query: What are the fines under Article 83(4)-(5)?")
        == "What are the fines under Article 83(4)-(5)?"
    )
    assert (
        _clean_rewritten_query('"§ 164.512(i)(2)(ii) waiver of authorization requirements (Note: preserved citation)."')
        == "§ 164.512(i)(2)(ii) waiver of authorization requirements."
    )
    assert (
        _clean_rewritten_query("Simplified query: HTTP/2 (RFC 9113) frame size limits (Rewritten for clarity)?")
        == "HTTP/2 (RFC 9113) frame size limits?"
    )
    unicode_q = "6698 sayılı KVKK Madde 11(1)(ç) kapsamında VERBİS yükümlülükleri nelerdir?"
    assert _clean_rewritten_query(unicode_q) == unicode_q


# --- 5. grade_retrieval_node (Case A, B, C & RERANK_MIN_SCORE_FLOOR) ---
def test_grade_retrieval_node_all_modes_and_score_floor(monkeypatch):
    """Verify Case A, Case B, Case C, RERANK_MIN_SCORE_FLOOR filtering, and absence of graded_sub_query_documents."""
    d_a1 = Document(page_content="sq1 high", metadata={"source": "a.pdf", "chunk_id": "a1"})
    d_a_low = Document(page_content="sq1 subfloor", metadata={"source": "a.pdf", "chunk_id": "a_low"})
    d_b1 = Document(page_content="sq2 high", metadata={"source": "b.pdf", "chunk_id": "b1"})
    d_b_mid = Document(page_content="sq2 mid", metadata={"source": "b.pdf", "chunk_id": "b_mid"})
    d_b_low = Document(page_content="sq2 subfloor", metadata={"source": "b.pdf", "chunk_id": "b_low"})
    d_ret = Document(page_content="retained doc", metadata={"source": "r.pdf", "chunk_id": "ret1", "rerank_score": 0.95})

    scores = {
        "a1": 0.90,
        "a_low": 0.01,
        "b1": 0.80,
        "b_mid": 0.20,
        "b_low": 0.01,
    }

    async def fake_rerank(query: str, docs: List[Document]) -> List[Dict[str, Any]]:
        ranked = [
            {
                "text": d.page_content,
                "score": scores.get((d.metadata or {}).get("chunk_id"), 0.0),
                "metadata": dict(d.metadata or {}),
            }
            for d in docs
        ]
        ranked.sort(key=lambda item: item["score"], reverse=True)
        return ranked

    monkeypatch.setattr(gr_mod, "_rerank_candidates", fake_rerank)
    monkeypatch.setattr(gr_mod, "RERANK_DEFAULT_THRESHOLD", 0.5)
    monkeypatch.setattr(gr_mod, "RERANK_MIN_DOCS", 3)
    monkeypatch.setattr(gr_mod, "RERANK_TOP_N", 6)
    monkeypatch.setattr(settings, "RERANK_MIN_SCORE_FLOOR", 0.1)

    # Case A: balanced_subquery filters out sub-floor padding (< 0.1)
    res_a = asyncio.run(
        gr_mod.grade_retrieval_node(
            {
                "question": "compare a and b",
                "documents": [d_a1, d_a_low, d_b1, d_b_mid, d_b_low],
                "sub_query_documents": {"sq1": [d_a1, d_a_low], "sq2": [d_b1, d_b_mid, d_b_low]},
                "retained_documents": [],
                "audit_logs": [],
            }
        )
    )
    assert res_a["audit_logs"][0]["mode"] == "balanced_subquery"
    assert "graded_sub_query_documents" not in res_a
    ids_a = {gr_mod._doc_chunk_id(d) for d in res_a["documents"]}
    assert ids_a == {"a1", "b1", "b_mid"}

    # Case B: reflective_merge excludes sub-floor docs and clears retained_documents
    res_b = asyncio.run(
        gr_mod.grade_retrieval_node(
            {
                "question": "missing b",
                "documents": [d_b_mid, d_b_low],
                "sub_query_documents": {"sq2": [d_b_mid, d_b_low]},
                "retained_documents": [d_ret],
                "audit_logs": [],
            }
        )
    )
    assert res_b["audit_logs"][0]["mode"] == "reflective_merge"
    assert res_b["retained_documents"] == []
    assert "graded_sub_query_documents" not in res_b
    ids_b = {gr_mod._doc_chunk_id(d) for d in res_b["documents"]}
    assert ids_b == {"ret1", "b_mid"}

    # Case C: single_query pads up to RERANK_MIN_DOCS only when score >= RERANK_MIN_SCORE_FLOOR
    res_c = asyncio.run(
        gr_mod.grade_retrieval_node(
            {
                "question": "single q",
                "documents": [d_a1, d_b_mid, d_b_low],
                "sub_query_documents": {},
                "retained_documents": [],
                "audit_logs": [],
            }
        )
    )
    assert res_c["audit_logs"][0]["mode"] == "single_query"
    assert "graded_sub_query_documents" not in res_c
    ids_c = [gr_mod._doc_chunk_id(d) for d in res_c["documents"]]
    assert ids_c == ["a1", "b_mid"]

    # Empty docs branch
    res_empty = asyncio.run(
        gr_mod.grade_retrieval_node(
            {"question": "empty", "documents": [], "sub_query_documents": {}, "retained_documents": [], "audit_logs": []}
        )
    )
    assert res_empty["is_relevant"] is False
    assert "graded_sub_query_documents" not in res_empty


# --- 6. fallback_node ---
def test_fallback_node_branches():
    """Verify deterministic fallback messages and audit reasons for empty vs exhausted retries."""
    out_empty = asyncio.run(fallback_node({"documents": [], "generation_hallucination_retry_count": 0}))
    assert out_empty["has_hallucination"] is False
    assert out_empty["audit_logs"][0]["node"] == "fallback_node"
    assert out_empty["audit_logs"][0]["reason"] == "no_relevant_documents"
    assert "could not find any relevant documents" in out_empty["generation"].lower()

    docs = [Document(page_content="Context.", metadata={"source": "doc.pdf"})]
    out_retry = asyncio.run(fallback_node({"documents": docs, "generation_hallucination_retry_count": 2}))
    assert out_retry["has_hallucination"] is False
    assert out_retry["audit_logs"][0]["reason"] == "max_hallucination_retries_exceeded"
    assert out_retry["audit_logs"][0]["retry_count"] == 2
    assert "factual consistency constraints" in out_retry["generation"].lower()


# --- 7. decompose_query_node ---
def test_decompose_query_node_branches(monkeypatch):
    """Verify multi-part dedupe+cap, single-part bypass, and exception fallback in decompose_query_node."""
    monkeypatch.setattr(settings, "MAX_SUB_QUERIES", 3)

    async def mock_multi(q: str) -> QueryPlan:
        return QueryPlan(
            is_multi_part=True,
            sub_queries=["  Part A  ", "part a", "Part B", "Part C", "Part D"],
        )

    monkeypatch.setattr(dec_mod, "_invoke_decomposer", mock_multi)
    res_mp = asyncio.run(dec_mod.decompose_query_node({"question": "Compare A, B, C, D", "audit_logs": []}))
    assert res_mp["is_multi_part"] is True
    assert res_mp["sub_queries"] == ["Part A", "Part B", "Part C"]
    assert res_mp["audit_logs"][0]["success"] is True
    assert res_mp["audit_logs"][0]["sub_query_count"] == 3

    async def mock_single(q: str) -> QueryPlan:
        return QueryPlan(is_multi_part=False, sub_queries=[q])

    monkeypatch.setattr(dec_mod, "_invoke_decomposer", mock_single)
    res_sp = asyncio.run(dec_mod.decompose_query_node({"question": "  Single question? ", "audit_logs": []}))
    assert res_sp["is_multi_part"] is False
    assert res_sp["sub_queries"] == ["Single question?"]
    assert res_sp["audit_logs"][0]["success"] is True

    async def mock_err(q: str) -> QueryPlan:
        raise RuntimeError("decomposer offline")

    monkeypatch.setattr(dec_mod, "_invoke_decomposer", mock_err)
    res_err = asyncio.run(dec_mod.decompose_query_node({"question": "Fallback question?", "audit_logs": []}))
    assert res_err["is_multi_part"] is False
    assert res_err["sub_queries"] == ["Fallback question?"]
    assert res_err["audit_logs"][0]["success"] is False


# --- 8. retrieve_node ---
def test_retrieve_node_single_rewrite_and_multipart(monkeypatch):
    """Verify retrieve_node single-query rewrite merge and multi-part sub_query_documents union dedupe."""
    monkeypatch.setattr(ret_mod, "_collection_supports_hybrid", lambda name: True)

    d_shared = Document(page_content="shared", metadata={"chunk_id": "c_shared", "source": "s1.pdf"})
    d_orig = Document(page_content="from original", metadata={"chunk_id": "c_orig", "source": "s1.pdf"})
    d_a = Document(page_content="only sq1", metadata={"chunk_id": "c_a", "source": "s1.pdf"})
    d_b = Document(page_content="only sq2", metadata={"chunk_id": "c_b", "source": "s2.pdf"})

    async def fake_fetch(query: str, top_k: int):
        if query == "rewritten q":
            return [(d_shared, 0.70)], ["s1.pdf"]
        if query == "original q":
            return [(d_shared, 0.95), (d_orig, 0.60)], []
        if query == "sq1":
            return [(d_shared, 0.90), (d_a, 0.80)], ["s1.pdf"]
        if query == "sq2":
            return [(d_shared, 0.85), (d_b, 0.75)], ["s2.pdf"]
        return [], []

    monkeypatch.setattr(ret_mod, "_fetch_documents_with_retry", fake_fetch)

    # Single-query rewrite merge
    res_single = asyncio.run(
        ret_mod.retrieve_node(
            {
                "original_question": "original q",
                "question": "rewritten q",
                "sub_queries": ["rewritten q"],
                "query_rewrite_retry_count": 1,
                "retained_documents": [],
                "audit_logs": [],
            }
        )
    )
    assert res_single["audit_logs"][0]["hybrid"] is True
    assert res_single["audit_logs"][0]["queries_used"] == ["rewritten q", "original q"]
    assert [d.metadata["chunk_id"] for d in res_single["documents"]] == ["c_shared", "c_orig"]
    assert res_single["documents"][0].metadata["retrieval_score"] == pytest.approx(0.95)
    assert len(res_single["sub_query_documents"]["rewritten q"]) == 2

    # Multi-part sub_query_documents + union dedupe
    res_multi = asyncio.run(
        ret_mod.retrieve_node(
            {
                "original_question": "sq1 and sq2",
                "question": "sq1 and sq2",
                "sub_queries": ["sq1", "sq2"],
                "query_rewrite_retry_count": 0,
                "retained_documents": [],
                "audit_logs": [],
            }
        )
    )
    assert set(res_multi["sub_query_documents"].keys()) == {"sq1", "sq2"}
    assert [d.metadata["chunk_id"] for d in res_multi["documents"]] == ["c_shared", "c_a", "c_b"]
    assert res_multi["sub_query_documents"]["sq1"][0].metadata["matched_sub_query"] == "sq1"
    assert res_multi["sub_query_documents"]["sq2"][0].metadata["matched_sub_query"] == "sq2"
    assert res_multi["audit_logs"][0]["per_sub_query_counts"] == {"sq1": 2, "sq2": 2}


# --- 9. catalog ---
def test_catalog_build_save_load_and_match(tmp_path):
    """Verify catalog PDF profiling, save/load round-trip, generic acronym match, and no legacy scraping."""
    pdf1 = tmp_path / "alpha_guide.pdf"
    doc1 = pymupdf.open()
    p1 = doc1.new_page()
    p1.insert_text(
        (72, 72),
        "45 CFR Parts 160 and 164\n"
        "Health Data Exchange Act (HDEA)\n"
        "www.example.org\n"
        "TEKOPIC2\n"
        "privacy notice requirements\n"
        "HDEA mandates encryption.\n",
    )
    doc1.save(str(pdf1))
    doc1.close()

    pdf2 = tmp_path / "beta_manual.pdf"
    doc2 = pymupdf.open()
    p2 = doc2.new_page()
    p2.insert_text(
        (72, 72),
        "Quantum Telemetry System Manual (QTSM)\n"
        "QTSM specifies sensor calibration steps.\n",
    )
    doc2.save(str(pdf2))
    doc2.close()

    catalog = build_catalog_from_pdfs(tmp_path, collection_name="test_col", avgdl=180.0)
    assert catalog["document_count"] == 2
    assert catalog["collection_name"] == "test_col"

    cat_path = tmp_path / "catalog.json"
    save_catalog(catalog, cat_path)
    loaded = load_catalog(str(cat_path))
    assert loaded["document_count"] == 2

    assert match_catalog_sources("What does HDEA require?", loaded) == ["alpha_guide.pdf"]
    assert match_catalog_sources("Explain QTSM calibration.", loaded) == ["beta_manual.pdf"]
    assert match_catalog_sources("Visit www.example.org about privacy rule and TEKOPIC2", loaded) == []

    all_aliases = {alias for entry in loaded["documents"] for alias in entry["aliases"]}
    assert "example" not in all_aliases
    assert "privacy rule" not in all_aliases
    assert "tekopic2" not in all_aliases


# --- 10. sparse ---
def test_sparse_bm25_identifiers_and_section_pairing():
    """Verify sparse tokenization of powers, EU/CFR citations, avgdl, and Section/paragraph pairing."""
    tokens, id_tokens = tokenize_for_bm25("Compute 10^25 FLOPs under Regulation 2024/1689 and § 164.514(e)")
    for expected in ("10^25", "2024/1689", "164.514", "section_164.514", "section_164.514_e"):
        assert expected in tokens
        assert expected in id_tokens

    assert compute_corpus_avgdl([]) == pytest.approx(220.0)
    avgdl = compute_corpus_avgdl(["Regulation 2024/1689 applies.", "Short note."])
    assert avgdl > 0.0

    doc_text = "[Document: Demo | Page 82 | Section: Article 83]\n4. Infringements shall be subject to fines."
    doc_vec = build_document_sparse_vector(doc_text, avgdl=20.0)
    q_vec = build_query_sparse_vector("What fine applies under Article 83(4)?")
    assert hash_token("article_83_4") in doc_vec.indices
    assert hash_token("83(4)") in doc_vec.indices
    assert hash_token("article_83_4") in q_vec.indices
    assert set(doc_vec.indices) & set(q_vec.indices)

    id_q = build_query_sparse_vector("10^25 2024/1689 § 164.514(e)")
    assert id_q.indices == sorted(set(id_q.indices))
    for tok in ("10^25", "2024/1689", "section_164.514_e"):
        pos = id_q.indices.index(hash_token(tok))
        assert id_q.values[pos] >= 1.6


# --- 11. splitter + loader ---
def test_splitter_carried_section_and_loader_artifacts():
    """Verify cross-page non-legal section tracking and preservation of prose fractions/dates/numbers."""
    pages = [
        Document(
            page_content="# Intro\n\nThis overview explains the laboratory objectives and safety preparation steps in detail.",
            metadata={"source": "lab.pdf", "doc_title": "Lab Manual", "page": 1},
        ),
        Document(
            page_content="## Methods\n\nSamples are prepared with calibrated pipettes and spun in a centrifuge for ten minutes.",
            metadata={"source": "lab.pdf", "doc_title": "Lab Manual", "page": 2},
        ),
        Document(
            page_content="Subsequent optical density readings are recorded every five minutes in the electronic logbook.",
            metadata={"source": "lab.pdf", "doc_title": "Lab Manual", "page": 3},
        ),
    ]
    chunks = chunk_documents(pages)
    by_page = {c.metadata["page"]: c for c in chunks}
    assert by_page[1].metadata["section"] == "Intro"
    assert by_page[2].metadata["section"] == "Methods"
    assert by_page[3].metadata["section"] == "Methods"

    sample = "3 / 4\n\n10000\n\n12.05.2024\n\nen"
    assert clean_markdown_artifacts(sample) == sample
