#!/usr/bin/env python3
"""Generate a dynamic 1280x720 animated GIF of the 7-node LangGraph StateGraph architecture.

Outputs:
  - assets/architecture_7node_flow.gif (1280x720, 15 fps, two-pass ffmpeg palette)
  - 6 QA keyframe PNGs in the scratch keyframes directory (optional via --keyframes-dir)

Renders at 1600x900 RGBA (1.25x supersampling) with soft Gaussian glow compositing,
downsamples via LANCZOS to 1280x720, encodes with ffmpeg two-pass palettegen/paletteuse,
and cleans up temporary frames in /tmp/arch_gif_frames.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"
DEFAULT_OUT_GIF = ASSETS_DIR / "architecture_7node_flow.gif"
TMP_FRAMES_DIR = Path("/tmp/arch_gif_frames")

# ---------------------------------------------------------------------------
# Canvas, Output & Palette Constants (matching generate_linkedin_visuals.py)
# ---------------------------------------------------------------------------
W, H = 1600, 900
OUT_W, OUT_H = 1280, 720
FPS = 15

RGB = Tuple[int, int, int]
RGBA = Tuple[int, int, int, int]


def rgb(hx: str) -> RGB:
    hx = hx.lstrip("#")
    return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))


def rgba(c: RGB, a: int) -> RGBA:
    return (c[0], c[1], c[2], max(0, min(255, int(a))))


def lerp_rgb(c1: RGB, c2: RGB, t: float) -> RGB:
    t = max(0.0, min(1.0, t))
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    if t < 0.5:
        return 4.0 * t * t * t
    return 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


BG = rgb("#0d1117")
DOT = rgb("#1b2330")
PANEL = rgb("#161b22")
SUBCARD = rgb("#121720")
BORDER = rgb("#30363d")
BORDER_SUB = rgb("#262f3b")
GRID = rgb("#21262d")
WHITE = rgb("#ffffff")

TXT = rgb("#f0f6fc")
TXT_SEC = rgb("#9aa4b2")
TXT_MUTED = rgb("#6e7681")

SLATE = rgb("#64748b")
SLATE_LT = rgb("#cbd5e1")
# Restrained Monochrome-Slate + Single Primary Accent (Ice-Blue) + Minimal Semantic States
ACCENT = rgb("#60a5fa")       # Primary active flow accent (calm ice-blue)
ACCENT_LT = rgb("#93c5fd")    # Highlight text / packet tint
ACCENT_BG = rgb("#152030")    # Subtle active tint
ACCENT_BD = rgb("#2b4c73")    # Muted active border
TRAIL = rgb("#4e7299")        # Soft visited path trail
IDLE_LINE = rgb("#323b49")    # Clean neutral idle edges
IDLE_BD = rgb("#2a323f")      # Clean neutral idle node borders
IDLE_STRIPE = rgb("#353f4f")  # Subtle neutral left bar on idle cards
IDLE_BADGE_BG = rgb("#181e28")
IDLE_BADGE_BD = rgb("#2c3544")
IDLE_BADGE_FG = rgb("#8892a0")

CYAN = ACCENT
CYAN_BG = ACCENT_BG
CYAN_BD = ACCENT_BD
EMERALD = rgb("#34d399")      # Muted emerald (only for Verified Answer)
EMERALD_LT = rgb("#6ee7b7")
EMERALD_BG = rgb("#112620")
EMERALD_BD = rgb("#1f5a47")
AMBER = rgb("#e5a93b")        # Soft warm amber (only for NLI retry catch)
AMBER_LT = rgb("#f0c36d")
AMBER_BG = rgb("#261f12")
AMBER_BD = rgb("#664c1e")
PURPLE = ACCENT               # Unified with primary ice-blue (no rainbow purple)
PURPLE_BG = ACCENT_BG
PURPLE_BD = ACCENT_BD
ROSE = rgb("#e06c75")         # Soft muted coral (only for active OOD / Fallback)
ROSE_BG = rgb("#271619")
ROSE_BD = rgb("#6b2d34")


# ---------------------------------------------------------------------------
# Font Cache
# ---------------------------------------------------------------------------
class Fonts:
    def __init__(self) -> None:
        self._cache: Dict[Tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

    def get(self, role: str, size: float) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        px = max(10, int(round(size)))
        key = (role, px)
        if key not in self._cache:
            specs = {
                "bold": ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
                "medium": ("/System/Library/Fonts/HelveticaNeue.ttc", 10),
                "regular": ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
                "mono_bold": ("/System/Library/Fonts/Menlo.ttc", 1),
                "mono": ("/System/Library/Fonts/Menlo.ttc", 0),
            }
            path, idx = specs[role]
            try:
                self._cache[key] = ImageFont.truetype(path, px, index=idx)
            except OSError:
                self._cache[key] = ImageFont.load_default()
        return self._cache[key]


def text_size(draw: ImageDraw.ImageDraw, text: str, font) -> Tuple[float, float]:
    bb = draw.textbbox((0, 0), text, font=font)
    return float(bb[2] - bb[0]), float(bb[3] - bb[1])


# ---------------------------------------------------------------------------
# Graph Topology Specification (Logical 1600x900, dy = -12 vs static diagram)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class NodeSpec:
    id: str
    kind: str  # "card" | "pill"
    rect: Tuple[float, float, float, float]
    title: str
    node_id: str = ""
    lines: Tuple[str, ...] = ()
    accent: RGB = CYAN
    fill: RGB = PANEL
    badge: str = ""
    badge_fg: RGB = CYAN
    badge_bg: RGB = CYAN_BG
    badge_bd: RGB = CYAN_BD
    pill_fg: RGB = TXT


@dataclass(frozen=True)
class EdgeSpec:
    id: str
    src: str
    dst: str
    pts: Tuple[Tuple[float, float], ...]
    color: RGB
    dashed: bool = False
    pill_text: str = ""
    pill_pos: Optional[Tuple[float, float]] = None
    pill_fg: RGB = TXT_SEC
    pill_bd: RGB = BORDER


DY = -12.0


def _sh(y: float) -> float:
    return y + DY


NODES: Dict[str, NodeSpec] = {
    "start": NodeSpec(
        id="start",
        kind="pill",
        rect=(52, _sh(228), 178, _sh(284)),
        title="User Query",
        accent=CYAN,
        fill=CYAN_BG,
        pill_fg=TXT,
    ),
    "decompose": NodeSpec(
        id="decompose",
        kind="card",
        rect=(220, _sh(178), 520, _sh(334)),
        title="1. Query Planner",
        node_id="decompose_query_node",
        lines=(
            "• Binary Router (single vs multi-part)",
            "• Pure Extractive Splitter (2–3 queries)",
            "• Preserves citations, 0 hallucinated arts",
        ),
        accent=PURPLE,
        fill=PANEL,
        badge="3B LoRA #0,#1",
        badge_fg=PURPLE,
        badge_bg=PURPLE_BG,
        badge_bd=PURPLE_BD,
    ),
    "retrieve": NodeSpec(
        id="retrieve",
        kind="card",
        rect=(575, _sh(178), 885, _sh(334)),
        title="2. Hybrid Retrieval",
        node_id="retrieve_node",
        lines=(
            "• Qdrant Dense (nomic-embed) + BM25 RRF",
            "• Auto-Catalog soft document filtering",
            "• Concurrent per-sub-query Top-K fetch",
        ),
        accent=CYAN,
        fill=PANEL,
        badge="Qdrant RRF",
        badge_fg=CYAN,
        badge_bg=CYAN_BG,
        badge_bd=CYAN_BD,
    ),
    "grade_retrieval": NodeSpec(
        id="grade_retrieval",
        kind="card",
        rect=(940, _sh(178), 1255, _sh(334)),
        title="3. Rerank & Balance",
        node_id="grade_retrieval_node",
        lines=(
            "• FlashRank MiniLM-L-12-v2 (header-aware)",
            "• Balanced sub-query slots (Top-8 chunks)",
            "• Min score floor + OOD relevance gate",
        ),
        accent=CYAN,
        fill=PANEL,
        badge="FlashRank",
        badge_fg=CYAN,
        badge_bg=CYAN_BG,
        badge_bd=CYAN_BD,
    ),
    "generate": NodeSpec(
        id="generate",
        kind="card",
        rect=(940, _sh(440), 1255, _sh(596)),
        title="4. Grounded Synthesis",
        node_id="generate_node",
        lines=(
            "• Hybrid: qwen2.5:7b-instruct (Ollama)",
            "• Or Full 3B: LoRA #3 (llama-server)",
            "• Reading-order context + retry feedback",
        ),
        accent=ACCENT,
        fill=PANEL,
        badge="7B / 3B #3",
        badge_fg=ACCENT_LT,
        badge_bg=ACCENT_BG,
        badge_bd=ACCENT_BD,
    ),
    "grade_hallucination": NodeSpec(
        id="grade_hallucination",
        kind="card",
        rect=(470, _sh(440), 825, _sh(596)),
        title="5. Hallucination Verifier",
        node_id="grade_hallucination_node",
        lines=(
            "• ModernBERT-large-nli (8K sliding window)",
            "• Whole-answer entailment & contradiction",
            "• Detects partial missing multi-part context",
        ),
        accent=ACCENT,
        fill=PANEL,
        badge="NLI 8K",
        badge_fg=ACCENT_LT,
        badge_bg=ACCENT_BG,
        badge_bd=ACCENT_BD,
    ),
    "reflect": NodeSpec(
        id="reflect",
        kind="card",
        rect=(44, _sh(440), 392, _sh(596)),
        title="6. Missing-Context Reflector",
        node_id="reflect_missing_context_node",
        lines=(
            "• Emits 1–2 targeted follow-up queries",
            "• Fast-exit [] when no info is missing",
            "• Retains top-4 docs for merged rerank",
        ),
        accent=PURPLE,
        fill=PANEL,
        badge="3B LoRA #2",
        badge_fg=PURPLE,
        badge_bg=PURPLE_BG,
        badge_bd=PURPLE_BD,
    ),
    "fallback": NodeSpec(
        id="fallback",
        kind="card",
        rect=(1305, _sh(300), 1548, _sh(456)),
        title="7. Fallback",
        node_id="fallback_node",
        lines=(
            "• Zero-LLM OOD cutoff",
            "• Safe abstention when",
            "  NLI retries exhaust",
        ),
        accent=ROSE,
        fill=SUBCARD,
        badge="Deterministic",
        badge_fg=ROSE,
        badge_bg=ROSE_BG,
        badge_bd=ROSE_BD,
    ),
    "end_verified": NodeSpec(
        id="end_verified",
        kind="pill",
        rect=(565, _sh(682), 730, _sh(742)),
        title="Verified Answer",
        accent=EMERALD,
        fill=EMERALD_BG,
        pill_fg=EMERALD_LT,
    ),
    "end_fallback": NodeSpec(
        id="end_fallback",
        kind="pill",
        rect=(1372, _sh(548), 1542, _sh(604)),
        title="END (Fallback)",
        accent=ROSE,
        fill=ROSE_BG,
        pill_fg=ROSE,
    ),
}

EDGES: Dict[str, EdgeSpec] = {
    "start->decompose": EdgeSpec(
        id="start->decompose",
        src="start",
        dst="decompose",
        pts=((178, _sh(256)), (220, _sh(256))),
        color=CYAN,
    ),
    "decompose->retrieve": EdgeSpec(
        id="decompose->retrieve",
        src="decompose",
        dst="retrieve",
        pts=((520, _sh(256)), (575, _sh(256))),
        color=CYAN,
    ),
    "retrieve->grade_retrieval": EdgeSpec(
        id="retrieve->grade_retrieval",
        src="retrieve",
        dst="grade_retrieval",
        pts=((885, _sh(256)), (940, _sh(256))),
        color=CYAN,
    ),
    "grade_retrieval->generate": EdgeSpec(
        id="grade_retrieval->generate",
        src="grade_retrieval",
        dst="generate",
        pts=((1097.5, _sh(334)), (1097.5, _sh(440))),
        color=ACCENT,
        pill_text="relevant docs >= 1",
        pill_pos=(1097.5, _sh(386)),
        pill_fg=ACCENT_LT,
        pill_bd=ACCENT_BD,
    ),
    "grade_retrieval->fallback": EdgeSpec(
        id="grade_retrieval->fallback",
        src="grade_retrieval",
        dst="fallback",
        pts=((1255, _sh(256)), (1426.5, _sh(256)), (1426.5, _sh(300))),
        color=ROSE,
        pill_text="0 passed (OOD)",
        pill_pos=(1384, _sh(256)),
        pill_fg=ROSE,
        pill_bd=ROSE_BD,
    ),
    "generate->grade_hallucination": EdgeSpec(
        id="generate->grade_hallucination",
        src="generate",
        dst="grade_hallucination",
        pts=((940, _sh(502)), (825, _sh(502))),
        color=ACCENT,
    ),
    "grade_hallucination->generate": EdgeSpec(
        id="grade_hallucination->generate",
        src="grade_hallucination",
        dst="generate",
        pts=((825, _sh(558)), (940, _sh(558))),
        color=AMBER,
        dashed=True,
        pill_text="retry < 2",
        pill_pos=(882.5, _sh(580)),
        pill_fg=AMBER_LT,
        pill_bd=AMBER_BD,
    ),
    "grade_hallucination->end_verified": EdgeSpec(
        id="grade_hallucination->end_verified",
        src="grade_hallucination",
        dst="end_verified",
        pts=((647.5, _sh(596)), (647.5, _sh(682))),
        color=EMERALD,
        pill_text="grounded / clean refusal",
        pill_pos=(647.5, _sh(638)),
        pill_fg=EMERALD_LT,
        pill_bd=EMERALD_BD,
    ),
    "grade_hallucination->fallback": EdgeSpec(
        id="grade_hallucination->fallback",
        src="grade_hallucination",
        dst="fallback",
        pts=((775, _sh(596)), (775, _sh(650)), (1336, _sh(650)), (1336, _sh(456))),
        color=ROSE,
        dashed=True,
        pill_text="hallucination retries exhausted (cap = 2)",
        pill_pos=(1090, _sh(650)),
        pill_fg=ROSE,
        pill_bd=ROSE_BD,
    ),
    "fallback->end_fallback": EdgeSpec(
        id="fallback->end_fallback",
        src="fallback",
        dst="end_fallback",
        pts=((1457, _sh(456)), (1457, _sh(548))),
        color=ROSE,
    ),
    "grade_hallucination->reflect": EdgeSpec(
        id="grade_hallucination->reflect",
        src="grade_hallucination",
        dst="reflect",
        pts=((470, _sh(502)), (392, _sh(502))),
        color=PURPLE,
        pill_text="missing info",
        pill_pos=(431, _sh(476)),
        pill_fg=PURPLE,
        pill_bd=PURPLE_BD,
    ),
    "reflect->grade_hallucination": EdgeSpec(
        id="reflect->grade_hallucination",
        src="reflect",
        dst="grade_hallucination",
        pts=((392, _sh(558)), (470, _sh(558))),
        color=TXT_SEC,
        dashed=True,
        pill_text="empty []",
        pill_pos=(431, _sh(580)),
        pill_fg=TXT_SEC,
        pill_bd=BORDER,
    ),
    "reflect->retrieve": EdgeSpec(
        id="reflect->retrieve",
        src="reflect",
        dst="retrieve",
        pts=((185, _sh(440)), (185, _sh(386)), (730, _sh(386)), (730, _sh(334))),
        color=PURPLE,
        dashed=True,
        pill_text="targeted follow-up queries (budget = 1)",
        pill_pos=(455, _sh(386)),
        pill_fg=PURPLE,
        pill_bd=PURPLE_BD,
    ),
}


# ---------------------------------------------------------------------------
# Scenarios & Real Benchmark Telemetry (v4_2_blind_generalization)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StepSpec:
    edge_id: str
    target_node: str
    step_tag: str
    hud_msg: str
    sub_q: str
    docs: str
    outcome_label: str
    outcome_val: str
    outcome_color: RGB
    docs_color: RGB = CYAN
    edge_frames: int = 4
    hold_frames: int = 6
    keyframe_name: Optional[str] = None
    keyframe_phase: str = "hold"  # "edge" | "hold"
    keyframe_idx: Optional[int] = None


@dataclass(frozen=True)
class ScenarioSpec:
    idx: int
    tab_label: str
    tab_tag: str
    query_id: str
    query_text: str
    accent: RGB
    accent_lt: RGB
    accent_bg: RGB
    accent_bd: RGB
    steps: Tuple[StepSpec, ...]


SCENARIOS: Tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        idx=0,
        tab_label="1. Cross-Doc Multi-Hop",
        tab_tag="FULL",
        query_id="leg_mh_xdoc03",
        query_text='"How do DSA and EU Data Act empower users to lodge authority complaints?"',
        accent=EMERALD,
        accent_lt=EMERALD_LT,
        accent_bg=EMERALD_BG,
        accent_bd=EMERALD_BD,
        steps=(
            StepSpec(
                edge_id="start->decompose",
                target_node="decompose",
                step_tag="NODE 1 · PLAN",
                hud_msg="3B LoRA #0->#1: is_multi_part=True -> 2 sub-queries [DSA, Data Act]",
                sub_q="2",
                docs="—",
                outcome_label="STATUS",
                outcome_val="MULTI-HOP",
                outcome_color=PURPLE,
                edge_frames=4,
                hold_frames=6,
            ),
            StepSpec(
                edge_id="decompose->retrieve",
                target_node="retrieve",
                step_tag="NODE 2 · RETRIEVE",
                hud_msg="Qdrant Hybrid RRF + Auto-Catalog -> 25 DSA + 25 Data Act (50 chunks)",
                sub_q="2",
                docs="50",
                outcome_label="STATUS",
                outcome_val="DUAL-HIT",
                outcome_color=CYAN,
                edge_frames=4,
                hold_frames=6,
            ),
            StepSpec(
                edge_id="retrieve->grade_retrieval",
                target_node="grade_retrieval",
                step_tag="NODE 3 · RERANK",
                hud_msg="FlashRank Balanced Top-8 (4 DSA + 4 Data Act, top=0.998) -> Pass",
                sub_q="2",
                docs="8 / 50",
                outcome_label="GATE",
                outcome_val="PASS",
                outcome_color=EMERALD_LT,
                edge_frames=4,
                hold_frames=6,
            ),
            StepSpec(
                edge_id="grade_retrieval->generate",
                target_node="generate",
                step_tag="NODE 4 · SYNTH",
                hud_msg="7B Hybrid: Synthesizes DSA Art. 53 + EU Data Act Art. 38",
                sub_q="2",
                docs="8 / 50",
                outcome_label="RETRY",
                outcome_val="0 / 2",
                outcome_color=TXT_SEC,
                edge_frames=5,
                hold_frames=6,
                keyframe_name="01_s1_multihop_edge_to_generate.png",
                keyframe_phase="edge",
                keyframe_idx=3,
            ),
            StepSpec(
                edge_id="generate->grade_hallucination",
                target_node="grade_hallucination",
                step_tag="NODE 5 · NLI 8K",
                hud_msg="ModernBERT 8K NLI: entail=0.51, contra=0.001 -> Grounded!",
                sub_q="2",
                docs="8 / 50",
                outcome_label="NLI",
                outcome_val="PASS",
                outcome_color=EMERALD_LT,
                edge_frames=4,
                hold_frames=7,
            ),
            StepSpec(
                edge_id="grade_hallucination->end_verified",
                target_node="end_verified",
                step_tag="END · VERIFIED",
                hud_msg="Verified Answer · FULL (Dual-Hit 8/8, 0 Errors vs Naive WRONG)",
                sub_q="2",
                docs="8 / 50",
                outcome_label="OUTCOME",
                outcome_val="FULL",
                outcome_color=EMERALD_LT,
                edge_frames=4,
                hold_frames=20,
                keyframe_name="02_s1_verified_answer.png",
                keyframe_phase="hold",
            ),
        ),
    ),
    ScenarioSpec(
        idx=1,
        tab_label="2. NLI Self-Correction",
        tab_tag="RETRY",
        query_id="leg_f08",
        query_text='"Data Act Art. 9 compensation caps for SME & not-for-profit recipients?"',
        accent=AMBER,
        accent_lt=AMBER_LT,
        accent_bg=AMBER_BG,
        accent_bd=AMBER_BD,
        steps=(
            StepSpec(
                edge_id="start->decompose",
                target_node="decompose",
                step_tag="NODE 1 · PLAN",
                hud_msg="3B LoRA #0: is_multi_part=False -> single query preserved",
                sub_q="1",
                docs="—",
                outcome_label="RETRY",
                outcome_val="0 / 2",
                outcome_color=TXT_SEC,
                edge_frames=3,
                hold_frames=4,
            ),
            StepSpec(
                edge_id="decompose->retrieve",
                target_node="retrieve",
                step_tag="NODE 2 · RETRIEVE",
                hud_msg="Auto-Catalog filter [eu_data_act_2023_2854.pdf] -> 50 chunks",
                sub_q="1",
                docs="50",
                outcome_label="RETRY",
                outcome_val="0 / 2",
                outcome_color=TXT_SEC,
                edge_frames=3,
                hold_frames=4,
            ),
            StepSpec(
                edge_id="retrieve->grade_retrieval",
                target_node="grade_retrieval",
                step_tag="NODE 3 · RERANK",
                hud_msg="FlashRank Top-8 (top=0.983) -> relevant docs >= 1",
                sub_q="1",
                docs="8 / 50",
                outcome_label="RETRY",
                outcome_val="0 / 2",
                outcome_color=TXT_SEC,
                edge_frames=3,
                hold_frames=4,
            ),
            StepSpec(
                edge_id="grade_retrieval->generate",
                target_node="generate",
                step_tag="NODE 4 · DRAFT #1",
                hud_msg="7B Hybrid: Draft #1 generated (341 chars)",
                sub_q="1",
                docs="8 / 50",
                outcome_label="RETRY",
                outcome_val="0 / 2",
                outcome_color=TXT_SEC,
                edge_frames=4,
                hold_frames=5,
            ),
            StepSpec(
                edge_id="generate->grade_hallucination",
                target_node="grade_hallucination",
                step_tag="NODE 5 · NLI ALERT",
                hud_msg="NLI 8K: contra=0.277 > 0.25 -> Hallucination caught!",
                sub_q="1",
                docs="8 / 50",
                outcome_label="RETRY",
                outcome_val="1 / 2",
                outcome_color=AMBER_LT,
                edge_frames=4,
                hold_frames=8,
            ),
            StepSpec(
                edge_id="grade_hallucination->generate",
                target_node="generate",
                step_tag="LOOP · RETRY 1/2",
                hud_msg="Strict regeneration with NLI grounding feedback",
                sub_q="1",
                docs="8 / 50",
                outcome_label="RETRY",
                outcome_val="1 / 2",
                outcome_color=AMBER_LT,
                edge_frames=6,
                hold_frames=7,
                keyframe_name="03_s2_nli_retry_loop.png",
                keyframe_phase="edge",
            ),
            StepSpec(
                edge_id="generate->grade_hallucination",
                target_node="grade_hallucination",
                step_tag="NODE 5 · NLI PASS",
                hud_msg="NLI 8K: entail=0.934, contra=0.0002 -> Grounded!",
                sub_q="1",
                docs="8 / 50",
                outcome_label="NLI",
                outcome_val="PASS",
                outcome_color=EMERALD_LT,
                edge_frames=4,
                hold_frames=7,
            ),
            StepSpec(
                edge_id="grade_hallucination->end_verified",
                target_node="end_verified",
                step_tag="END · RECOVERED",
                hud_msg="Verified Answer · Self-Corrected (contra 0.28 -> 0.00)",
                sub_q="1",
                docs="8 / 50",
                outcome_label="OUTCOME",
                outcome_val="RECOVERED",
                outcome_color=EMERALD_LT,
                edge_frames=4,
                hold_frames=20,
            ),
        ),
    ),
    ScenarioSpec(
        idx=2,
        tab_label="3. Reflector & Safety Cap",
        tab_tag="CAP=2",
        query_id="leg_mh_xdoc06",
        query_text='"Compare cross-border mutual assistance under DSA vs EU Data Act."',
        accent=PURPLE,
        accent_lt=PURPLE,
        accent_bg=PURPLE_BG,
        accent_bd=PURPLE_BD,
        steps=(
            StepSpec(
                edge_id="start->decompose",
                target_node="decompose",
                step_tag="NODE 1 · PLAN",
                hud_msg="3B LoRA #0->#1: Split into 2 cross-doc sub-queries",
                sub_q="2",
                docs="—",
                outcome_label="REFLECT",
                outcome_val="0 / 1",
                outcome_color=TXT_SEC,
                edge_frames=3,
                hold_frames=3,
            ),
            StepSpec(
                edge_id="decompose->retrieve",
                target_node="retrieve",
                step_tag="NODE 2 · RETRIEVE",
                hud_msg="Dual-Hit 50 chunks fetched (DSA + EU Data Act)",
                sub_q="2",
                docs="50",
                outcome_label="REFLECT",
                outcome_val="0 / 1",
                outcome_color=TXT_SEC,
                edge_frames=3,
                hold_frames=3,
            ),
            StepSpec(
                edge_id="retrieve->grade_retrieval",
                target_node="grade_retrieval",
                step_tag="NODE 3 · RERANK",
                hud_msg="Dual-Hit 50 chunks -> FlashRank Balanced Top-8 (top=0.999)",
                sub_q="2",
                docs="8 / 50",
                outcome_label="REFLECT",
                outcome_val="0 / 1",
                outcome_color=TXT_SEC,
                edge_frames=3,
                hold_frames=3,
            ),
            StepSpec(
                edge_id="grade_retrieval->generate",
                target_node="generate",
                step_tag="NODE 4 · DRAFT #1",
                hud_msg="7B Hybrid: Draft #1 notes partial gap in cross-border detail",
                sub_q="2",
                docs="8 / 50",
                outcome_label="REFLECT",
                outcome_val="0 / 1",
                outcome_color=TXT_SEC,
                edge_frames=3,
                hold_frames=4,
            ),
            StepSpec(
                edge_id="generate->grade_hallucination",
                target_node="grade_hallucination",
                step_tag="NODE 5 · GAP CHECK",
                hud_msg="Missing multi-part context flagged -> route to Reflector",
                sub_q="2",
                docs="8 / 50",
                outcome_label="REFLECT",
                outcome_val="1 / 1",
                outcome_color=PURPLE,
                edge_frames=3,
                hold_frames=5,
            ),
            StepSpec(
                edge_id="grade_hallucination->reflect",
                target_node="reflect",
                step_tag="NODE 6 · REFLECT",
                hud_msg="3B LoRA #2 Reflector: verifies context -> fast-exit []",
                sub_q="2",
                docs="8 / 50",
                outcome_label="REFLECT",
                outcome_val="EMPTY []",
                outcome_color=PURPLE,
                edge_frames=5,
                hold_frames=8,
                keyframe_name="04_s3_reflector_active.png",
                keyframe_phase="hold",
            ),
            StepSpec(
                edge_id="reflect->grade_hallucination",
                target_node="grade_hallucination",
                step_tag="NODE 5 · NLI #1",
                hud_msg="NLI Check #1: entail=0.20 < 0.40 -> Retry 1/2",
                sub_q="2",
                docs="8 / 50",
                outcome_label="RETRY",
                outcome_val="1 / 2",
                outcome_color=AMBER_LT,
                edge_frames=4,
                hold_frames=6,
            ),
            StepSpec(
                edge_id="grade_hallucination->generate",
                target_node="generate",
                step_tag="LOOP · RETRY #2",
                hud_msg="Strict regeneration attempt #2 with grounding constraints",
                sub_q="2",
                docs="8 / 50",
                outcome_label="RETRY",
                outcome_val="1 / 2",
                outcome_color=AMBER_LT,
                edge_frames=4,
                hold_frames=3,
            ),
            StepSpec(
                edge_id="generate->grade_hallucination",
                target_node="grade_hallucination",
                step_tag="NODE 5 · CAP HIT",
                hud_msg="Retry #2 NLI: entail=0.29 < 0.40 -> Retries exhausted (cap=2)",
                sub_q="2",
                docs="8 / 50",
                outcome_label="RETRY",
                outcome_val="2 / 2",
                outcome_color=ROSE,
                edge_frames=3,
                hold_frames=6,
            ),
            StepSpec(
                edge_id="grade_hallucination->fallback",
                target_node="fallback",
                step_tag="NODE 7 · SAFETY CAP",
                hud_msg="Deterministic Fallback: Safe abstention (0 fabricated claims)",
                sub_q="2",
                docs="8 / 50",
                outcome_label="SAFETY",
                outcome_val="CAP 2/2",
                outcome_color=ROSE,
                edge_frames=8,
                hold_frames=6,
                keyframe_name="05_s3_safety_cap_fallback.png",
                keyframe_phase="edge",
            ),
            StepSpec(
                edge_id="fallback->end_fallback",
                target_node="end_fallback",
                step_tag="END · FALLBACK",
                hud_msg="END (Fallback) · Safe Abstention vs Naive 7B WRONG",
                sub_q="2",
                docs="8 / 50",
                outcome_label="OUTCOME",
                outcome_val="SAFE ABSTAIN",
                outcome_color=ROSE,
                edge_frames=3,
                hold_frames=20,
            ),
        ),
    ),
    ScenarioSpec(
        idx=3,
        tab_label="4. Zero-LLM OOD Cutoff",
        tab_tag="OOD",
        query_id="ood_fb_ood01",
        query_text='"How does North Atlantic thermohaline circulation regulate heat transport?"',
        accent=ROSE,
        accent_lt=ROSE,
        accent_bg=ROSE_BG,
        accent_bd=ROSE_BD,
        steps=(
            StepSpec(
                edge_id="start->decompose",
                target_node="decompose",
                step_tag="NODE 1 · PLAN",
                hud_msg="3B LoRA #0: Single query -> pass to Hybrid Retrieval",
                sub_q="1",
                docs="—",
                outcome_label="LLM CALLS",
                outcome_val="0",
                outcome_color=TXT_SEC,
                edge_frames=4,
                hold_frames=4,
            ),
            StepSpec(
                edge_id="decompose->retrieve",
                target_node="retrieve",
                step_tag="NODE 2 · RETRIEVE",
                hud_msg="Qdrant Hybrid Search -> 50 candidate chunks fetched",
                sub_q="1",
                docs="50",
                outcome_label="LLM CALLS",
                outcome_val="0",
                outcome_color=TXT_SEC,
                edge_frames=4,
                hold_frames=4,
            ),
            StepSpec(
                edge_id="retrieve->grade_retrieval",
                target_node="grade_retrieval",
                step_tag="NODE 3 · OOD GATE",
                hud_msg="FlashRank: 0/50 chunks passed floor 0.03 -> Out-of-Domain!",
                sub_q="1",
                docs="0 / 50",
                docs_color=ROSE,
                outcome_label="GATE",
                outcome_val="0 PASSED",
                outcome_color=ROSE,
                edge_frames=4,
                hold_frames=7,
            ),
            StepSpec(
                edge_id="grade_retrieval->fallback",
                target_node="fallback",
                step_tag="NODE 7 · ZERO-LLM",
                hud_msg="Zero-LLM Deterministic Cutoff — 0 generation tokens spent",
                sub_q="1",
                docs="0 / 50",
                docs_color=ROSE,
                outcome_label="LLM GEN",
                outcome_val="0 TOKENS",
                outcome_color=ROSE,
                edge_frames=6,
                hold_frames=7,
                keyframe_name="06_s4_ood_cutoff.png",
                keyframe_phase="edge",
                keyframe_idx=1,
            ),
            StepSpec(
                edge_id="fallback->end_fallback",
                target_node="end_fallback",
                step_tag="END · OOD CUTOFF",
                hud_msg="END (Fallback) · Instant OOD Rejection (0 Hallucination)",
                sub_q="1",
                docs="0 / 50",
                docs_color=ROSE,
                outcome_label="OUTCOME",
                outcome_val="OOD CUTOFF",
                outcome_color=ROSE,
                edge_frames=4,
                hold_frames=20,
            ),
        ),
    ),
)


# ---------------------------------------------------------------------------
# Polyline Geometry Utilities
# ---------------------------------------------------------------------------
def polyline_lengths(pts: Sequence[Tuple[float, float]]) -> Tuple[List[float], float]:
    cum = [0.0]
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        cum.append(cum[-1] + math.hypot(x2 - x1, y2 - y1))
    return cum, cum[-1]


def point_at_frac(pts: Sequence[Tuple[float, float]], frac: float) -> Tuple[float, float]:
    cum, total = polyline_lengths(pts)
    if total <= 1e-6:
        return pts[0]
    target = max(0.0, min(1.0, frac)) * total
    for i in range(len(pts) - 1):
        if target <= cum[i + 1] or i == len(pts) - 2:
            seg = max(1e-6, cum[i + 1] - cum[i])
            local = max(0.0, min(1.0, (target - cum[i]) / seg))
            x = pts[i][0] + (pts[i + 1][0] - pts[i][0]) * local
            y = pts[i][1] + (pts[i + 1][1] - pts[i][1]) * local
            return (x, y)
    return pts[-1]


def sub_polyline(
    pts: Sequence[Tuple[float, float]],
    start_frac: float,
    end_frac: float,
) -> List[Tuple[float, float]]:
    start_frac = max(0.0, min(1.0, start_frac))
    end_frac = max(start_frac, min(1.0, end_frac))
    if end_frac - start_frac <= 1e-5:
        p = point_at_frac(pts, start_frac)
        return [p, p]
    cum, total = polyline_lengths(pts)
    if total <= 1e-6:
        return [pts[0], pts[-1]]
    s_dist = start_frac * total
    e_dist = end_frac * total
    out: List[Tuple[float, float]] = [point_at_frac(pts, start_frac)]
    for i in range(1, len(pts) - 1):
        if s_dist < cum[i] < e_dist:
            out.append(pts[i])
    out.append(point_at_frac(pts, end_frac))
    return out


# ---------------------------------------------------------------------------
# Base Canvas & Drawing Primitives
# ---------------------------------------------------------------------------
def build_base_canvas() -> Image.Image:
    img = Image.new("RGBA", (W, H), (*BG, 255))
    draw = ImageDraw.Draw(img)
    step = 24
    for y in range(step, H, step):
        for x in range(step, W, step):
            draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(*DOT, 255))
    draw.rounded_rectangle(
        (14, 14, W - 14, H - 14),
        radius=16,
        outline=(*BORDER, 255),
        width=2,
    )
    return img


def draw_badge(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    font,
    fg: RGB,
    bg: RGB,
    bd: RGB,
    pad_x: float = 9,
    pad_y: float = 4,
    centered: bool = False,
) -> float:
    tw, th = text_size(draw, text, font)
    bw = tw + 2 * pad_x
    bh = th + 2 * pad_y
    x1 = x - bw / 2 if centered else x
    y1 = y - bh / 2 if centered else y
    draw.rounded_rectangle(
        (x1, y1, x1 + bw, y1 + bh),
        radius=bh / 2,
        fill=(*bg, 255),
        outline=(*bd, 255),
        width=1,
    )
    draw.text((x1 + bw / 2, y1 + bh / 2), text, font=font, fill=(*fg, 255), anchor="mm")
    return bw


def draw_polyline(
    draw: ImageDraw.ImageDraw,
    pts: Sequence[Tuple[float, float]],
    color: RGBA,
    width: float = 2.6,
    dashed: bool = False,
    with_arrow: bool = True,
    head_len: float = 11.0,
    head_w: float = 6.0,
) -> None:
    if len(pts) < 2:
        return
    w = max(1, int(round(width)))
    if not dashed:
        draw.line(list(pts), fill=color, width=w, joint="curve")
    else:
        dash = 10.0
        gap = 7.0
        for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
            dist = math.hypot(x2 - x1, y2 - y1)
            if dist < 1:
                continue
            ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
            pos = 0.0
            while pos < dist:
                end = min(dist, pos + dash)
                draw.line(
                    [(x1 + ux * pos, y1 + uy * pos), (x1 + ux * end, y1 + uy * end)],
                    fill=color,
                    width=w,
                )
                pos += dash + gap

    if with_arrow:
        (x1, y1), (x2, y2) = pts[-2], pts[-1]
        if math.hypot(x2 - x1, y2 - y1) < 1e-4:
            return
        ang = math.atan2(y2 - y1, x2 - x1)
        p_tip = (x2, y2)
        p_left = (
            x2 - head_len * math.cos(ang) + head_w * math.sin(ang),
            y2 - head_len * math.sin(ang) - head_w * math.cos(ang),
        )
        p_right = (
            x2 - head_len * math.cos(ang) - head_w * math.sin(ang),
            y2 - head_len * math.sin(ang) + head_w * math.cos(ang),
        )
        draw.polygon([p_tip, p_left, p_right], fill=color)


def draw_edge_pill(
    draw: ImageDraw.ImageDraw,
    glow_draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    font,
    fg: RGB,
    bd: RGB,
    state: str,  # "inactive" | "visited" | "active"
) -> None:
    tw, th = text_size(draw, text, font)
    pw, ph = tw + 16, th + 9
    rect = (cx - pw / 2, cy - ph / 2, cx + pw / 2, cy + ph / 2)

    if state == "inactive":
        draw_fg = TXT_MUTED
        draw_bd = IDLE_BD
        fill_col = BG
        bw = 1
    elif state == "visited":
        draw_fg = lerp_rgb(TXT_SEC, fg, 0.55)
        draw_bd = lerp_rgb(BORDER, bd, 0.70)
        fill_col = SUBCARD
        bw = 1
    else:  # active
        draw_fg = lerp_rgb(fg, WHITE, 0.25)
        draw_bd = lerp_rgb(fg, WHITE, 0.12)
        fill_col = lerp_rgb(BG, fg, 0.18)
        bw = 2
        glow_draw.rounded_rectangle(rect, radius=6, outline=rgba(fg, 165), width=4)

    draw.rounded_rectangle(rect, radius=6, fill=(*fill_col, 255), outline=(*draw_bd, 255), width=bw)
    draw.text((cx, cy), text, font=font, fill=(*draw_fg, 255), anchor="mm")


# ---------------------------------------------------------------------------
# Header, Nodes, Edges, Packet & HUD Renderers
# ---------------------------------------------------------------------------
def draw_header(
    draw: ImageDraw.ImageDraw,
    glow_draw: ImageDraw.ImageDraw,
    fonts: Fonts,
    scenario: ScenarioSpec,
    scenario_progress: float,
    global_t: float,
) -> None:
    # Top row title
    draw.text(
        (52, 30),
        "Self-Reflective Agentic RAG — Live 7-Node LangGraph Execution",
        font=fonts.get("bold", 25),
        fill=(*TXT, 255),
    )

    # Top-right live trace pill (steady per-scenario glow to keep GIF dirty rects compact)
    pill_x1, pill_y1, pill_x2, pill_y2 = 1236, 29, 1548, 57
    draw.rounded_rectangle(
        (pill_x1, pill_y1, pill_x2, pill_y2),
        radius=14,
        fill=(*SUBCARD, 255),
        outline=(*BORDER, 255),
        width=1,
    )
    dot_col = ACCENT_LT
    glow_draw.ellipse((pill_x1 + 11, pill_y1 + 9, pill_x1 + 21, pill_y1 + 19), fill=rgba(ACCENT, 150))
    draw.ellipse((pill_x1 + 12, pill_y1 + 10, pill_x1 + 20, pill_y1 + 18), fill=(*dot_col, 255))
    draw.text(
        (pill_x1 + 28, (pill_y1 + pill_y2) / 2),
        "LIVE TRACE · 4 REAL BLIND-EVAL RUNS",
        font=fonts.get("mono_bold", 11.5),
        fill=(*TXT_SEC, 255),
        anchor="lm",
    )

    # Sub-row: 4 Scenario Tabs (y = 72..112) — unified calm slate + single ice-blue active highlight
    tab_y1, tab_y2 = 72.0, 112.0
    tab_h = tab_y2 - tab_y1
    gap = 16.0
    total_w = 1548.0 - 52.0
    tab_w = (total_w - 3.0 * gap) / 4.0

    for sc in SCENARIOS:
        x1 = 52.0 + sc.idx * (tab_w + gap)
        x2 = x1 + tab_w
        is_active = sc.idx == scenario.idx

        if is_active:
            bg_col = rgb("#161e2b")
            bd_col = ACCENT
            txt_col = TXT
            dot_c = ACCENT_LT
            glow_draw.rounded_rectangle(
                (x1, tab_y1, x2, tab_y2),
                radius=10,
                outline=rgba(ACCENT, 115),
                width=3,
            )
            draw.rounded_rectangle(
                (x1, tab_y1, x2, tab_y2),
                radius=10,
                fill=(*bg_col, 255),
                outline=(*bd_col, 255),
                width=2,
            )
            # Progress track & bar along bottom inside edge
            bar_x1 = x1 + 10
            bar_x2 = x2 - 10
            bar_y1 = tab_y2 - 5.5
            bar_y2 = tab_y2 - 2.5
            draw.rounded_rectangle(
                (bar_x1, bar_y1, bar_x2, bar_y2),
                radius=2,
                fill=(*rgb("#222d3d"), 255),
            )
            fill_x2 = bar_x1 + max(4.0, (bar_x2 - bar_x1) * max(0.0, min(1.0, scenario_progress)))
            draw.rounded_rectangle(
                (bar_x1, bar_y1, fill_x2, bar_y2),
                radius=2,
                fill=(*ACCENT_LT, 255),
            )
            tag_fg = ACCENT_LT
            tag_bg = rgb("#121a26")
            tag_bd = ACCENT_BD
        else:
            bg_col = SUBCARD
            bd_col = BORDER_SUB
            txt_col = TXT_MUTED
            dot_c = rgb("#3a4454")
            draw.rounded_rectangle(
                (x1, tab_y1, x2, tab_y2),
                radius=10,
                fill=(*bg_col, 255),
                outline=(*bd_col, 255),
                width=1,
            )
            tag_fg = TXT_MUTED
            tag_bg = BG
            tag_bd = IDLE_BD

        cy = tab_y1 + (tab_h - (3.0 if is_active else 0.0)) / 2.0
        draw.ellipse((x1 + 14, cy - 4.5, x1 + 23, cy + 4.5), fill=(*dot_c, 255))
        draw.text(
            (x1 + 31, cy),
            sc.tab_label,
            font=fonts.get("bold" if is_active else "medium", 13.5),
            fill=(*txt_col, 255),
            anchor="lm",
        )
        # Right micro-tag inside tab
        tf = fonts.get("mono_bold", 10.5)
        tw, _ = text_size(draw, sc.tab_tag, tf)
        draw_badge(
            draw,
            x2 - tw - 26,
            cy - 10,
            sc.tab_tag,
            tf,
            tag_fg,
            tag_bg,
            tag_bd,
            pad_x=7,
            pad_y=3,
        )


def draw_node_element(
    draw: ImageDraw.ImageDraw,
    glow_draw: ImageDraw.ImageDraw,
    fonts: Fonts,
    spec: NodeSpec,
    state: str,  # "inactive" | "visited" | "active"
    pulse: float,
) -> None:
    x1, y1, x2, y2 = spec.rect

    if spec.kind == "pill":
        rad = (y2 - y1) / 2.0
        if state == "inactive":
            fill_c = SUBCARD
            bd_c = IDLE_BD
            fg_c = TXT_MUTED
            bw = 1
        elif state == "visited":
            fill_c = rgb("#161f2d")
            bd_c = TRAIL
            fg_c = SLATE_LT
            bw = 2
        else:
            fill_c = lerp_rgb(spec.fill, spec.accent, 0.18 + 0.05 * pulse)
            bd_c = lerp_rgb(spec.accent, WHITE, 0.20)
            fg_c = WHITE if spec.id == "start" else lerp_rgb(spec.pill_fg, WHITE, 0.25)
            bw = 2
            glow_draw.rounded_rectangle(
                (x1 - 2, y1 - 2, x2 + 2, y2 + 2),
                radius=rad + 2,
                outline=rgba(spec.accent, int(155 + 45 * pulse)),
                width=7,
            )
            glow_draw.rounded_rectangle(
                (x1, y1, x2, y2),
                radius=rad,
                fill=rgba(spec.accent, int(40 + 20 * pulse)),
            )

        draw.rounded_rectangle((x1, y1, x2, y2), radius=rad, fill=(*fill_c, 255), outline=(*bd_c, 255), width=bw)
        fsize = 15 if spec.id != "end_fallback" else 14
        draw.text(((x1 + x2) / 2.0, (y1 + y2) / 2.0), spec.title, font=fonts.get("bold", fsize), fill=(*fg_c, 255), anchor="mm")
        return

    # Standard 7-node card — calm neutral monochrome when idle, clean trail when visited, luminous focus when active
    if state == "inactive":
        fill_c = SUBCARD
        bd_c = IDLE_BD
        stripe_c = IDLE_STRIPE
        title_c = rgb("#8c96a5")
        id_c = rgb("#646f7e")
        body_c = rgb("#6b7585")
        bfg = IDLE_BADGE_FG
        bbg = IDLE_BADGE_BG
        bbd = IDLE_BADGE_BD
        bw = 1
    elif state == "visited":
        fill_c = rgb("#161d28")
        bd_c = TRAIL
        stripe_c = lerp_rgb(TRAIL, spec.accent, 0.35)
        title_c = rgb("#d5dde8")
        id_c = lerp_rgb(TRAIL, ACCENT_LT, 0.45)
        body_c = TXT_SEC
        bfg = SLATE_LT
        bbg = rgb("#1a2332")
        bbd = rgb("#324966")
        bw = 2
    else:  # active
        fill_c = lerp_rgb(PANEL, spec.accent, 0.09 + 0.03 * pulse)
        bd_c = lerp_rgb(spec.accent, WHITE, 0.25)
        stripe_c = lerp_rgb(spec.accent, WHITE, 0.20)
        title_c = WHITE
        id_c = lerp_rgb(spec.accent, WHITE, 0.24)
        body_c = lerp_rgb(TXT_SEC, TXT, 0.55)
        bfg = lerp_rgb(spec.badge_fg, WHITE, 0.20)
        bbg = lerp_rgb(PANEL, spec.accent, 0.16)
        bbd = lerp_rgb(spec.accent, WHITE, 0.10)
        bw = 2
        # Soft restrained luminous halo on glow layer
        glow_draw.rounded_rectangle(
            (x1 - 2, y1 - 2, x2 + 2, y2 + 2),
            radius=14,
            outline=rgba(spec.accent, int(150 + 50 * pulse)),
            width=7,
        )
        glow_draw.rounded_rectangle(
            (x1, y1, x2, y2),
            radius=12,
            fill=rgba(spec.accent, int(26 + 14 * pulse)),
        )

    draw.rounded_rectangle((x1, y1, x2, y2), radius=12, fill=(*fill_c, 255), outline=(*bd_c, 255), width=bw)
    draw.rounded_rectangle((x1 + 3, y1 + 12, x1 + 8, y2 - 12), radius=3, fill=(*stripe_c, 255))

    draw.text((x1 + 20, y1 + 16), spec.title, font=fonts.get("bold", 16), fill=(*title_c, 255))
    draw.text((x1 + 20, y1 + 39), spec.node_id, font=fonts.get("mono", 11.5), fill=(*id_c, 255))

    if spec.badge:
        bf = fonts.get("mono_bold", 10.6)
        tw, _ = text_size(draw, spec.badge, bf)
        draw_badge(draw, x2 - tw - 26, y1 + 14, spec.badge, bf, bfg, bbg, bbd, pad_x=7.5, pad_y=3.5)

    # Pulsing live status dot + ACTIVE label cleanly aligned on row 2 right (zero overlap on all 7 nodes)
    if state == "active":
        dot_cx = x2 - 64
        dot_cy = y1 + 45.5
        ring_r = 5.0 + 3.5 * pulse
        glow_draw.ellipse(
            (dot_cx - ring_r, dot_cy - ring_r, dot_cx + ring_r, dot_cy + ring_r),
            fill=rgba(spec.accent, int(210 * (1.0 - 0.35 * pulse))),
        )
        draw.ellipse((dot_cx - 4, dot_cy - 4, dot_cx + 4, dot_cy + 4), fill=(*lerp_rgb(spec.accent, WHITE, 0.35), 255))
        draw.text(
            (dot_cx + 8, dot_cy),
            "LIVE",
            font=fonts.get("mono_bold", 10.5),
            fill=(*lerp_rgb(spec.accent, WHITE, 0.28), 255),
            anchor="lm",
        )
    elif state == "visited":
        dot_cx = x2 - 20
        dot_cy = y1 + 45.5
        draw.ellipse((dot_cx - 3.5, dot_cy - 3.5, dot_cx + 3.5, dot_cy + 3.5), fill=(*lerp_rgb(BG, spec.accent, 0.85), 255))

    ly = y1 + 64
    for ln in spec.lines:
        draw.text((x1 + 20, ly), ln, font=fonts.get("regular", 12.5), fill=(*body_c, 255))
        ly += 20


def draw_edges_and_packet(
    draw: ImageDraw.ImageDraw,
    glow_draw: ImageDraw.ImageDraw,
    fonts: Fonts,
    visited_edges: Set[str],
    active_edge_id: Optional[str],
    packet_progress: Optional[float],  # 0..1 when traveling along active_edge_id, None during node hold
) -> None:
    ef = fonts.get("medium", 11.5)

    # 1. Draw all base edges (inactive & visited first, then active edge on top)
    edge_order = [eid for eid in EDGES if eid != active_edge_id]
    if active_edge_id:
        edge_order.append(active_edge_id)

    for eid in edge_order:
        es = EDGES[eid]
        if eid == active_edge_id:
            if packet_progress is not None:
                u = ease_in_out_cubic(packet_progress)
                # Preview base line ahead of packet
                preview_c = lerp_rgb(BG, es.color, 0.58)
                draw_polyline(draw, es.pts, (*preview_c, 255), width=2.6, dashed=es.dashed, with_arrow=True)
                # Illuminated traversed segment behind packet
                trav = sub_polyline(es.pts, 0.0, u)
                bright_c = lerp_rgb(es.color, WHITE, 0.22)
                glow_draw.line(trav, fill=rgba(es.color, 220), width=8, joint="curve")
                draw_polyline(draw, trav, (*bright_c, 255), width=3.4, dashed=False, with_arrow=(u > 0.96))
            else:
                # Active edge just finished traversal (node hold) -> stays brightly lit
                bright_c = lerp_rgb(es.color, WHITE, 0.16)
                glow_draw.line(list(es.pts), fill=rgba(es.color, 165), width=7, joint="curve")
                draw_polyline(draw, es.pts, (*bright_c, 255), width=3.2, dashed=es.dashed, with_arrow=True)
        elif eid in visited_edges:
            vis_c = lerp_rgb(TRAIL, es.color, 0.35)
            draw_polyline(draw, es.pts, (*vis_c, 255), width=2.5, dashed=es.dashed, with_arrow=True)
        else:
            draw_polyline(draw, es.pts, (*IDLE_LINE, 255), width=1.9, dashed=es.dashed, with_arrow=True)

    # 2. Draw glowing traveling packet + comet trail BEHIND edge condition pills so pill text stays 100% legible
    if active_edge_id and packet_progress is not None:
        es = EDGES[active_edge_id]
        u = ease_in_out_cubic(packet_progress)
        _, total_len = polyline_lengths(es.pts)
        tail_frac = min(0.45, 58.0 / max(40.0, total_len))

        # Segmented glowing comet tail
        tail_steps = 8
        for k in range(tail_steps):
            f0 = max(0.0, u - tail_frac * (1.0 - k / tail_steps))
            f1 = max(0.0, u - tail_frac * (1.0 - (k + 1) / tail_steps))
            if f1 <= f0 + 1e-5:
                continue
            seg = sub_polyline(es.pts, f0, f1)
            alpha_ratio = (k + 1) / tail_steps
            col = lerp_rgb(es.color, WHITE, 0.55 * alpha_ratio)
            glow_draw.line(seg, fill=rgba(es.color, int(230 * alpha_ratio)), width=int(5 + 5 * alpha_ratio), joint="curve")
            draw.line(seg, fill=rgba(col, int(255 * alpha_ratio)), width=max(2, int(2.5 + 2.5 * alpha_ratio)), joint="curve")

        px, py = point_at_frac(es.pts, u)
        # Soft bloom on glow layer + crisp bright packet head
        glow_draw.ellipse((px - 15, py - 15, px + 15, py + 15), fill=rgba(es.color, 235))
        draw.ellipse((px - 8, py - 8, px + 8, py + 8), fill=rgba(es.color, 220))
        draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=(*WHITE, 255))

    # 3. Draw all edge pills cleanly above edge lines & traveling packet
    for eid in edge_order:
        es = EDGES[eid]
        if not es.pill_text or es.pill_pos is None:
            continue
        if eid == active_edge_id:
            pstate = "active"
        elif eid in visited_edges:
            pstate = "visited"
        else:
            pstate = "inactive"
        draw_edge_pill(draw, glow_draw, es.pill_pos[0], es.pill_pos[1], es.pill_text, ef, es.pill_fg, es.pill_bd, pstate)


def draw_hud(
    draw: ImageDraw.ImageDraw,
    glow_draw: ImageDraw.ImageDraw,
    fonts: Fonts,
    scenario: ScenarioSpec,
    step: StepSpec,
    is_edge_phase: bool,
) -> None:
    x1, y1, x2, y2 = 52.0, 760.0, 1548.0, 866.0

    # Clean neutral dark HUD panel (zero neon outer glow)
    draw.rounded_rectangle(
        (x1, y1, x2, y2),
        radius=12,
        fill=(*SUBCARD, 255),
        outline=(*BORDER, 255),
        width=1,
    )
    # Subtle left accent stripe
    draw.rounded_rectangle((x1 + 3, y1 + 12, x1 + 7, y2 - 12), radius=2, fill=(*ACCENT, 255))

    # Row 1 (Left): neutral query_id badge + real query text
    qid_font = fonts.get("mono_bold", 11.8)
    bw = draw_badge(
        draw,
        x1 + 22,
        y1 + 16,
        scenario.query_id,
        qid_font,
        SLATE_LT,
        IDLE_BADGE_BG,
        BORDER,
        pad_x=9,
        pad_y=4.5,
    )
    draw.text(
        (x1 + 22 + bw + 12, y1 + 27.5),
        scenario.query_text,
        font=fonts.get("bold", 15.2),
        fill=(*TXT, 255),
        anchor="lm",
    )

    # Row 2 (Left): active step tag + real live telemetry readout
    tag_text = ("▶ " if is_edge_phase else "● ") + step.step_tag
    tag_font = fonts.get("mono_bold", 11.2)
    tag_fg = step.outcome_color if step.target_node in ("end_verified", "end_fallback") else ACCENT_LT
    tag_bg = lerp_rgb(BG, tag_fg, 0.14)
    tag_bd = lerp_rgb(BORDER, tag_fg, 0.40)
    tbw = draw_badge(
        draw,
        x1 + 22,
        y1 + 59,
        tag_text,
        tag_font,
        tag_fg,
        tag_bg,
        tag_bd,
        pad_x=9,
        pad_y=4.5,
    )
    draw.text(
        (x1 + 22 + tbw + 12, y1 + 70.5),
        step.hud_msg,
        font=fonts.get("mono", 13.5),
        fill=(*lerp_rgb(TXT_SEC, TXT, 0.65), 255),
        anchor="lm",
    )

    # Vertical divider
    div_x = 1094.0
    draw.line([(div_x, y1 + 14), (div_x, y2 - 14)], fill=(*BORDER, 255), width=1)

    # Right section: 3 clean neutral telemetry cards (crisp white numbers; subtle semantic tint only on alerts/outcomes)
    outcome_val_col = (
        step.outcome_color
        if step.outcome_color in (EMERALD_LT, EMERALD, AMBER_LT, AMBER, ROSE)
        else TXT
    )
    cards = [
        ("SUB-QUERIES", step.sub_q, TXT),
        ("DOCS / RERANK", step.docs, ROSE if step.docs == "0 / 50" else (TXT if step.docs != "—" else TXT_MUTED)),
        (step.outcome_label, step.outcome_val, outcome_val_col),
    ]
    cx = div_x + 16.0
    card_w = 136.0
    card_gap = 10.0
    cy1, cy2 = y1 + 16.0, y2 - 16.0

    for label, val, col in cards:
        draw.rounded_rectangle(
            (cx, cy1, cx + card_w, cy2),
            radius=9,
            fill=(*PANEL, 255),
            outline=(*BORDER, 255),
            width=1,
        )
        draw.text(
            (cx + card_w / 2.0, cy1 + 19),
            label,
            font=fonts.get("mono_bold", 10.0),
            fill=(*TXT_MUTED, 255),
            anchor="mm",
        )
        val_font = fonts.get("mono_bold", 15.5 if len(val) <= 8 else 13.0)
        draw.text(
            (cx + card_w / 2.0, cy1 + 49),
            val,
            font=val_font,
            fill=(*col, 255),
            anchor="mm",
        )
        cx += card_w + card_gap


# ---------------------------------------------------------------------------
# Frame State & Rendering Pipeline
# ---------------------------------------------------------------------------
@dataclass
class FrameState:
    scenario: ScenarioSpec
    step: StepSpec
    visited_nodes: Set[str]
    visited_edges: Set[str]
    active_node: Optional[str]
    active_edge: Optional[str]
    packet_progress: Optional[float]  # 0..1 during edge flight, None during node hold
    scenario_progress: float
    global_frame_idx: int
    keyframe_name: Optional[str] = None


def render_frame(base_canvas: Image.Image, fonts: Fonts, st: FrameState) -> Image.Image:
    canvas = base_canvas.copy()
    glow_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    fg_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))

    glow_draw = ImageDraw.Draw(glow_layer)
    fg_draw = ImageDraw.Draw(fg_layer)

    global_t = st.global_frame_idx / float(FPS)
    # Gentle breathing pulse during active steps; steady luminous glow on terminal holds for clean GIF compression
    if st.active_node in ("end_verified", "end_fallback"):
        pulse = 0.72
    else:
        raw_p = 0.5 + 0.5 * math.sin(global_t * 2.0 * math.pi * 1.4)
        pulse = round(raw_p * 3.0) / 3.0

    # Header & Scenario Tabs
    draw_header(fg_draw, glow_draw, fonts, st.scenario, st.scenario_progress, global_t)

    # Edges & Traveling Packet
    draw_edges_and_packet(
        fg_draw,
        glow_draw,
        fonts,
        visited_edges=st.visited_edges,
        active_edge_id=st.active_edge,
        packet_progress=st.packet_progress,
    )

    # Nodes & Terminal Pills
    for nid, spec in NODES.items():
        if nid == st.active_node:
            nstate = "active"
        elif nid in st.visited_nodes:
            nstate = "visited"
        else:
            nstate = "inactive"
        draw_node_element(fg_draw, glow_draw, fonts, spec, nstate, pulse)

    # Bottom Live Execution HUD
    draw_hud(
        fg_draw,
        glow_draw,
        fonts,
        st.scenario,
        st.step,
        is_edge_phase=(st.packet_progress is not None),
    )

    # Composite: Base -> Soft Gaussian Glow -> Crisp Foreground
    blurred_glow = glow_layer.filter(ImageFilter.GaussianBlur(radius=7.5))
    out = Image.alpha_composite(canvas, blurred_glow)
    out = Image.alpha_composite(out, fg_layer)
    return out.convert("RGB")


def build_timeline() -> List[FrameState]:
    timeline: List[FrameState] = []
    global_idx = 0

    for sc in SCENARIOS:
        total_sc_frames = sum(s.edge_frames + s.hold_frames for s in sc.steps)
        sc_frame = 0

        visited_nodes: Set[str] = {"start"}
        visited_edges: Set[str] = set()

        for step in sc.steps:
            is_terminal = step.target_node in ("end_verified", "end_fallback")
            # Phase 1: Packet gliding along edge
            for ef_i in range(step.edge_frames):
                # Keep packet cleanly between 0.10 and 0.92 across edge frames
                frac = (ef_i + 0.5) / float(step.edge_frames)
                kf = None
                target_ef = step.keyframe_idx if step.keyframe_idx is not None else (step.edge_frames // 2)
                if step.keyframe_name and step.keyframe_phase == "edge" and ef_i == target_ef:
                    kf = step.keyframe_name
                timeline.append(
                    FrameState(
                        scenario=sc,
                        step=step,
                        visited_nodes=set(visited_nodes),
                        visited_edges=set(visited_edges),
                        active_node=EDGES[step.edge_id].src,
                        active_edge=step.edge_id,
                        packet_progress=frac,
                        scenario_progress=(sc_frame + 1) / float(total_sc_frames),
                        global_frame_idx=global_idx,
                        keyframe_name=kf,
                    )
                )
                sc_frame += 1
                global_idx += 1

            # Edge arrived at target node
            visited_edges.add(step.edge_id)
            visited_nodes.add(step.target_node)

            # Phase 2: Target node active dwell
            for hf_i in range(step.hold_frames):
                kf = None
                target_hf = step.keyframe_idx if step.keyframe_idx is not None else min(4, step.hold_frames // 2)
                if step.keyframe_name and step.keyframe_phase == "hold" and hf_i == target_hf:
                    kf = step.keyframe_name
                # Snap progress bar to 100% during terminal hold so static terminal frames compress near-zero bytes
                prog = 1.0 if is_terminal else (sc_frame + 1) / float(total_sc_frames)
                timeline.append(
                    FrameState(
                        scenario=sc,
                        step=step,
                        visited_nodes=set(visited_nodes),
                        visited_edges=set(visited_edges),
                        active_node=step.target_node,
                        active_edge=step.edge_id,
                        packet_progress=None,
                        scenario_progress=prog,
                        global_frame_idx=global_idx,
                        keyframe_name=kf,
                    )
                )
                sc_frame += 1
                global_idx += 1

    return timeline


def encode_gif_ffmpeg(frames_dir: Path, out_gif: Path, fps: int) -> None:
    palette_path = frames_dir / "palette.png"
    pattern = str(frames_dir / "frame_%04d.png")
    out_gif.parent.mkdir(parents=True, exist_ok=True)

    cmd_palette = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-i",
        pattern,
        "-vf",
        "palettegen=max_colors=256:stats_mode=diff",
        str(palette_path),
    ]
    cmd_gif = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-i",
        pattern,
        "-i",
        str(palette_path),
        "-lavfi",
        "paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
        "-loop",
        "0",
        str(out_gif),
    ]
    subprocess.run(cmd_palette, check=True)
    subprocess.run(cmd_gif, check=True)


def encode_mp4_ffmpeg(frames_dir: Path, out_mp4: Path, fps: int) -> None:
    pattern = str(frames_dir / "frame_%04d.png")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-i",
        pattern,
        "-r",
        "30",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        "-preset",
        "slow",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render dynamic 7-node LangGraph architecture GIF/MP4.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_GIF, help="Output GIF path")
    parser.add_argument("--out-mp4", type=Path, default=None, help="Optional native 1600x900 H.264 MP4 output path")
    parser.add_argument("--skip-gif", action="store_true", help="Skip GIF generation when rendering MP4 only")
    parser.add_argument(
        "--append-slide",
        type=Path,
        default=None,
        help="Optional 1600x900 PNG slide (e.g. benchmark chart) crossfaded at the end of the MP4",
    )
    parser.add_argument("--slide-hold-sec", type=float, default=5.5, help="Hold duration (sec) for appended MP4 slide")
    parser.add_argument(
        "--keyframes-dir",
        type=Path,
        default=None,
        help="Optional directory to write 6 QA keyframe PNGs",
    )
    parser.add_argument("--crossfade-frames", type=int, default=3, help="Blend frames between scenarios")
    args = parser.parse_args()

    fonts = Fonts()
    base_canvas = build_base_canvas()
    timeline = build_timeline()

    # Prepare clean temporary frame directory outside workspace
    if TMP_FRAMES_DIR.exists():
        shutil.rmtree(TMP_FRAMES_DIR)
    TMP_FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    if args.keyframes_dir:
        args.keyframes_dir.mkdir(parents=True, exist_ok=True)

    render_native_hd = args.out_mp4 is not None
    scenario_imgs_gif: List[List[Image.Image]] = [[] for _ in SCENARIOS]
    scenario_imgs_hd: List[List[Image.Image]] = [[] for _ in SCENARIOS]
    saved_keyframes: List[Path] = []

    for st in timeline:
        img_full = render_frame(base_canvas, fonts, st)
        if render_native_hd:
            scenario_imgs_hd[st.scenario.idx].append(img_full)
        if not args.skip_gif or args.keyframes_dir:
            img_small = img_full.resize((OUT_W, OUT_H), Image.Resampling.LANCZOS)
            if not args.skip_gif:
                scenario_imgs_gif[st.scenario.idx].append(img_small)
            if st.keyframe_name and args.keyframes_dir:
                kf_path = args.keyframes_dir / st.keyframe_name
                img_small.save(kf_path, "PNG", optimize=True)
                saved_keyframes.append(kf_path)

    cf = max(0, args.crossfade_frames)
    num_sc = len(SCENARIOS)

    try:
        if not args.skip_gif:
            out_idx = 0
            for s_idx in range(num_sc):
                imgs = scenario_imgs_gif[s_idx]
                next_imgs = scenario_imgs_gif[(s_idx + 1) % num_sc]
                for img in imgs:
                    img.save(TMP_FRAMES_DIR / f"frame_{out_idx:04d}.png", "PNG")
                    out_idx += 1
                if cf > 0:
                    src_img, dst_img = imgs[-1], next_imgs[0]
                    for k in range(1, cf + 1):
                        alpha = k / float(cf + 1)
                        Image.blend(src_img, dst_img, alpha).save(
                            TMP_FRAMES_DIR / f"frame_{out_idx:04d}.png", "PNG"
                        )
                        out_idx += 1

            encode_gif_ffmpeg(TMP_FRAMES_DIR, args.out, FPS)
            size_mb = args.out.stat().st_size / (1024 * 1024)
            duration_s = out_idx / float(FPS)
            print(f"Generated GIF: {args.out}")
            print(
                f"Dimensions: {OUT_W}x{OUT_H} | FPS: {FPS} | Frames: {out_idx} | Duration: {duration_s:.2f}s | Size: {size_mb:.2f} MB"
            )

        if args.out_mp4 is not None:
            # Reset tmp frames for full-resolution 1600x900 MP4 sequence
            shutil.rmtree(TMP_FRAMES_DIR)
            TMP_FRAMES_DIR.mkdir(parents=True, exist_ok=True)

            out_idx = 0
            for s_idx in range(num_sc):
                imgs = scenario_imgs_hd[s_idx]
                for img in imgs:
                    img.save(TMP_FRAMES_DIR / f"frame_{out_idx:04d}.png", "PNG")
                    out_idx += 1
                if s_idx < num_sc - 1 and cf > 0:
                    src_img, dst_img = imgs[-1], scenario_imgs_hd[s_idx + 1][0]
                    for k in range(1, cf + 1):
                        alpha = k / float(cf + 1)
                        Image.blend(src_img, dst_img, alpha).save(
                            TMP_FRAMES_DIR / f"frame_{out_idx:04d}.png", "PNG"
                        )
                        out_idx += 1

            if args.append_slide is not None:
                slide_img = Image.open(args.append_slide).convert("RGB")
                if slide_img.size != (W, H):
                    slide_img = slide_img.resize((W, H), Image.Resampling.LANCZOS)
                src_img = scenario_imgs_hd[-1][-1]
                slide_cf = max(6, cf * 2)  # smooth ~0.4-0.5s transition to benchmark slide
                for k in range(1, slide_cf + 1):
                    alpha = ease_in_out_cubic(k / float(slide_cf + 1))
                    Image.blend(src_img, slide_img, alpha).save(
                        TMP_FRAMES_DIR / f"frame_{out_idx:04d}.png", "PNG"
                    )
                    out_idx += 1
                hold_frames = max(1, int(round(args.slide_hold_sec * FPS)))
                for _ in range(hold_frames):
                    slide_img.save(TMP_FRAMES_DIR / f"frame_{out_idx:04d}.png", "PNG")
                    out_idx += 1

            encode_mp4_ffmpeg(TMP_FRAMES_DIR, args.out_mp4, FPS)
            size_mb = args.out_mp4.stat().st_size / (1024 * 1024)
            duration_s = out_idx / float(FPS)
            print(f"Generated MP4: {args.out_mp4}")
            print(
                f"Dimensions: {W}x{H} | Source FPS: {FPS} (30fps H.264) | Frames: {out_idx} | Duration: {duration_s:.2f}s | Size: {size_mb:.2f} MB"
            )
    finally:
        if TMP_FRAMES_DIR.exists():
            shutil.rmtree(TMP_FRAMES_DIR)

    if saved_keyframes:
        print("Keyframes:")
        for p in saved_keyframes:
            print(f"  - {p}")


if __name__ == "__main__":
    main()
