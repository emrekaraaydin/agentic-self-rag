"""Lightweight async client for llama-server per-request Multi-LoRA inference."""

import asyncio
import json
import logging
import urllib.request
from typing import Any, Dict, List, Optional

from config import settings
from src.chains.models import MissingContextPlan, QueryPlan
from src.prompts.system_prompts import (
    GENERATOR_SYSTEM_PROMPT,
    REFLECTION_SYSTEM_PROMPT,
    ROUTER_SYSTEM_PROMPT,
    SPLITTER_SYSTEM_PROMPT,
)

logger = logging.getLogger(__name__)

_ROUTER_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {"is_multi_part": {"type": "boolean"}},
    "required": ["is_multi_part"],
    "additionalProperties": False,
}

_SPLITTER_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "sub_queries": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 2,
            "maxItems": 3,
        }
    },
    "required": ["sub_queries"],
    "additionalProperties": False,
}

_REFLECTOR_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "missing_sub_queries": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 0,
            "maxItems": 2,
        }
    },
    "required": ["missing_sub_queries"],
    "additionalProperties": False,
}


def _configured_lora_ids(extra_ids: List[int]) -> List[int]:
    """Return ordered list of all loaded llama-server LoRA adapter IDs for explicit zeroing."""
    parsed: List[int] = []
    for raw in settings.LLAMA_SERVER_LORA_IDS.split(","):
        token = raw.strip()
        if token:
            parsed.append(int(token))
    for lid in extra_ids:
        if int(lid) not in parsed:
            parsed.append(int(lid))
    return parsed


def _build_lora_selector(
    active_id: int,
    all_ids: List[int],
    active_scale: float = 1.0,
) -> List[Dict[str, Any]]:
    """Explicitly enable one adapter (active_scale) and zero all others (scale=0.0) per request."""
    seen = set()
    entries: List[Dict[str, Any]] = []
    for lid in all_ids:
        if lid in seen:
            continue
        seen.add(lid)
        entries.append({"id": int(lid), "scale": float(active_scale) if lid == active_id else 0.0})
    return entries


def _post_chat_json_sync(
    system_prompt: str,
    user_content: str,
    schema: Dict[str, Any],
    active_lora_id: int,
    all_lora_ids: List[int],
    max_tokens: int,
) -> Dict[str, Any]:
    """Call llama-server /v1/chat/completions with per-request LoRA selection and JSON schema."""
    endpoint = f"{settings.LLAMA_SERVER_URL.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": settings.LLAMA_SERVER_MODEL,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "lora": _build_lora_selector(active_lora_id, all_lora_ids),
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "structured_output",
                "strict": True,
                "schema": schema,
            },
        },
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=settings.REQUEST_TIMEOUT) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    return json.loads(content)


def _post_chat_text_sync(
    system_prompt: str,
    user_content: str,
    active_lora_id: int,
    all_lora_ids: List[int],
    max_tokens: int,
    active_scale: float = 1.0,
) -> str:
    """Call llama-server /v1/chat/completions with per-request LoRA selection for free-text generation."""
    endpoint = f"{settings.LLAMA_SERVER_URL.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": settings.LLAMA_SERVER_MODEL,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "lora": _build_lora_selector(active_lora_id, all_lora_ids, active_scale=active_scale),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=settings.REQUEST_TIMEOUT) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"]).strip()


async def invoke_two_stage_decomposer(question: str) -> QueryPlan:
    """Run Adapter 1 (Router) and conditionally Adapter 2 (Pure Extractive Splitter) on llama-server."""
    router_id = settings.DECOMPOSER_ROUTER_LORA_ID
    splitter_id = settings.DECOMPOSER_SPLITTER_LORA_ID
    all_ids = _configured_lora_ids([router_id, splitter_id])
    user_msg = f"User question:\n\n{question}"

    route_out = await asyncio.to_thread(
        _post_chat_json_sync,
        ROUTER_SYSTEM_PROMPT,
        user_msg,
        _ROUTER_JSON_SCHEMA,
        router_id,
        all_ids,
        24,
    )
    is_mp = bool(route_out.get("is_multi_part", False))
    if not is_mp:
        return QueryPlan(is_multi_part=False, sub_queries=[question])

    split_out = await asyncio.to_thread(
        _post_chat_json_sync,
        SPLITTER_SYSTEM_PROMPT,
        user_msg,
        _SPLITTER_JSON_SCHEMA,
        splitter_id,
        all_ids,
        256,
    )
    sub_queries = [
        str(q).strip()
        for q in (split_out.get("sub_queries") or [])
        if str(q).strip()
    ]
    if len(sub_queries) < 2:
        logger.warning("Two-stage splitter returned <2 sub_queries; falling back to single query.")
        return QueryPlan(is_multi_part=False, sub_queries=[question])
    return QueryPlan(is_multi_part=True, sub_queries=sub_queries)


async def invoke_reflector_lora(
    question: str,
    previous_queries: str,
    draft_answer: str,
) -> MissingContextPlan:
    """Run Adapter 3 (Missing-Context Reflector) on llama-server with per-request LoRA selection."""
    reflector_id = settings.REFLECTOR_LORA_ID
    all_ids = _configured_lora_ids([reflector_id])
    user_msg = (
        f"Original question:\n{question}\n\n"
        f"Previous search queries:\n{previous_queries}\n\n"
        f"Draft answer:\n{draft_answer}"
    )
    refl_out = await asyncio.to_thread(
        _post_chat_json_sync,
        REFLECTION_SYSTEM_PROMPT,
        user_msg,
        _REFLECTOR_JSON_SCHEMA,
        reflector_id,
        all_ids,
        192,
    )
    missing_sub_queries = [
        str(q).strip()
        for q in (refl_out.get("missing_sub_queries") or [])
        if str(q).strip()
    ][:2]
    return MissingContextPlan(missing_sub_queries=missing_sub_queries)


async def invoke_generator_lora(
    context: str,
    question: str,
    retry_notes: str = "",
    max_tokens: int = 1024,
    lora_id: Optional[int] = None,
    lora_scale: Optional[float] = None,
) -> str:
    """Run Adapter 4 (Grounded RAG Generator) on llama-server with per-request LoRA isolation."""
    generator_id = settings.GENERATOR_LORA_ID if lora_id is None else int(lora_id)
    default_scale = getattr(settings, "LLAMA_GENERATOR_LORA_SCALE", 1.0)
    effective_scale = float(default_scale if lora_scale is None else lora_scale)
    all_ids = _configured_lora_ids([generator_id])
    user_msg = f"Context:\n{context}\n\nQuestion: {question}\n\n{retry_notes}"
    return await asyncio.to_thread(
        _post_chat_text_sync,
        GENERATOR_SYSTEM_PROMPT,
        user_msg,
        generator_id,
        all_ids,
        max_tokens,
        effective_scale,
    )
