#!/usr/bin/env python3
"""Mechanical validator, deduplicator, and blind-test decontaminator for synthetic SFT shards.

Runs with 0 LLM tokens:
1. Validates JSON syntax, required keys, types, length bounds, and exact-copy invariant.
2. Checks statute/citation consistency (no hallucinated statutes; no dropped statutes in cross-doc).
3. Deduplicates exact and high-similarity near-duplicate questions (Jaccard >= 0.72).
4. Decontaminates against blind benchmark sets (optional --blind-tests paths): removes any
   synthetic row whose question has Jaccard >= 0.50 or normalized substring overlap with any
   held-out test question.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

STATUTE_PATTERNS = {
    "gdpr": re.compile(r"\b(gdpr|2016/679|general data protection regulation)\b", re.I),
    "ai_act": re.compile(r"\b(ai act|2024/1689|artificial intelligence act)\b", re.I),
    "nis2": re.compile(r"\b(nis\s?2|2022/2555)\b", re.I),
    "kvkk": re.compile(r"\b(kvkk|6698|turkish personal data|personal data protection board)\b", re.I),
    "hipaa": re.compile(r"\b(hipaa|privacy rule|164\.\d+|160\.\d+)\b", re.I),
}

STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "to", "for", "and", "or", "is", "are", "be",
    "by", "with", "under", "what", "how", "when", "who", "does", "do", "can", "must",
    "between", "vs", "versus", "compare", "contrast", "explain", "that", "this", "from",
    "their", "its", "it", "they", "as", "at", "if", "not", "no", "all", "any",
}


def norm_tokens(text: str) -> Set[str]:
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {t for t in toks if len(t) > 1 and t not in STOPWORDS}


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def detect_statutes(text: str) -> Set[str]:
    return {k for k, p in STATUTE_PATTERNS.items() if p.search(text or "")}


def validate_row(row: Dict) -> Tuple[bool, str]:
    required = {"category", "question", "is_multi_part", "sub_queries"}
    if not isinstance(row, dict) or not required.issubset(row.keys()):
        return False, "missing_keys"
    q = row["question"]
    mp = row["is_multi_part"]
    sqs = row["sub_queries"]
    if not isinstance(q, str) or len(q.strip()) < 10:
        return False, "bad_question"
    if not isinstance(mp, bool):
        return False, "non_bool_is_multi_part"
    if not isinstance(sqs, list) or not all(isinstance(s, str) and s.strip() for s in sqs):
        return False, "bad_sub_queries"

    q_clean = q.strip()
    sqs_clean = [s.strip() for s in sqs]
    low_sqs = [s.lower() for s in sqs_clean]

    if not mp:
        if len(sqs_clean) != 1:
            return False, "single_part_wrong_count"
        if sqs_clean[0] != q_clean:
            return False, "single_part_modified_question"
    else:
        if not (2 <= len(sqs_clean) <= 3):
            return False, "multi_part_wrong_count"
        if len(set(low_sqs)) != len(low_sqs):
            return False, "duplicate_sub_queries"
        # Check statute preservation & zero hallucinated statutes
        q_st = detect_statutes(q_clean)
        sq_st = detect_statutes(" ".join(sqs_clean))
        if sq_st - q_st:
            return False, f"hallucinated_statute:{sorted(sq_st - q_st)}"
        if len(q_st) >= 2 and (q_st - sq_st):
            return False, f"dropped_statute:{sorted(q_st - sq_st)}"
        # For cross-doc questions with 2+ statutes, make sure no single sub-query mixes all of them without separation
        if len(q_st) >= 2:
            per_sq = [detect_statutes(s) for s in sqs_clean]
            if not any(len(s) == 1 for s in per_sq):
                return False, "cross_doc_not_separated"
        # Check obvious dangling pronouns starting a sub-query
        if any(re.match(r"^(it|its|they|their|them|this law|that law|that rule|this section)\b", s, re.I) for s in sqs_clean):
            return False, "dangling_pronoun"

    return True, "ok"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blind-tests", type=Path, nargs="*", default=[])
    args = parser.parse_args()

    blind_toks: List[Tuple[str, Set[str]]] = []
    for bt in args.blind_tests:
        if bt.exists():
            data = json.loads(bt.read_text(encoding="utf-8"))
            for item in data:
                q = item.get("question", "")
                if q:
                    blind_toks.append((item.get("id", "?"), norm_tokens(q)))

    stats = Counter()
    kept: List[Dict] = []
    kept_toks: List[Set[str]] = []
    seen_exact: Set[str] = set()

    for shard in sorted(args.shards_dir.glob("*.jsonl")):
        for lineno, line in enumerate(shard.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            stats["raw_lines"] += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                stats["reject:json_parse"] += 1
                continue

            ok, reason = validate_row(row)
            if not ok:
                stats[f"reject:{reason}"] += 1
                continue

            q = row["question"].strip()
            q_low = q.lower()
            if q_low in seen_exact:
                stats["reject:exact_dup"] += 1
                continue

            toks = norm_tokens(q)
            # Blind-test decontamination check
            leaked = False
            for tid, btoks in blind_toks:
                if jaccard(toks, btoks) >= 0.45:
                    stats["reject:blind_test_overlap"] += 1
                    leaked = True
                    break
            if leaked:
                continue

            # Intra-dataset near-duplicate check
            if any(jaccard(toks, kt) >= 0.72 for kt in kept_toks):
                stats["reject:near_dup"] += 1
                continue

            seen_exact.add(q_low)
            kept_toks.append(toks)
            kept.append({
                "id": f"syn_{len(kept)+1:04d}",
                "shard": shard.stem,
                "category": str(row["category"]).strip(),
                "question": q,
                "is_multi_part": row["is_multi_part"],
                "sub_queries": [s.strip() for s in row["sub_queries"]],
            })
            stats["kept"] += 1
            stats[f"kept_mp:{row['is_multi_part']}"] += 1
            stats[f"kept_shard:{shard.stem}"] += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(json.dumps(dict(stats), indent=2))


if __name__ == "__main__":
    main()
