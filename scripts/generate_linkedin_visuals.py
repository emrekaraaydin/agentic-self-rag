#!/usr/bin/env python3
"""Generate clean, high-resolution LinkedIn & README visuals for the 7-node Agentic RAG pipeline.

Outputs (2x supersampled 3200x1800 -> LANCZOS 1600x900 PNG):
  - assets/architecture_7node.png        (Clean 7-node StateGraph architecture diagram)
  - assets/blind_legal_50_benchmark.png  (Unseen EU DSA + Data Act 3-arm blind benchmark chart)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = (
    ROOT
    / "evaluation"
    / "results"
    / "v4_2_blind_generalization"
    / "blind_legal_50_comparison_report.json"
)
ASSETS_DIR = ROOT / "assets"

# ---------------------------------------------------------------------------
# Theme & Supersampling Constants
# ---------------------------------------------------------------------------
W, H = 1600, 900
SCALE = 2
SW, SH = W * SCALE, H * SCALE


def rgb(hx: str) -> Tuple[int, int, int]:
    hx = hx.lstrip("#")
    return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))


BG = rgb("#0d1117")
DOT = rgb("#1b2330")
PANEL = rgb("#161b22")
SUBCARD = rgb("#121720")
BORDER = rgb("#30363d")
BORDER_SUB = rgb("#262f3b")
GRID = rgb("#21262d")

TXT = rgb("#f0f6fc")
TXT_SEC = rgb("#9aa4b2")
TXT_MUTED = rgb("#6e7681")

# Series / Accent Palette
SLATE = rgb("#64748b")
SLATE_LT = rgb("#cbd5e1")
CYAN = rgb("#38bdf8")
CYAN_BG = rgb("#0d2233")
CYAN_BD = rgb("#1e5b88")
EMERALD = rgb("#22c55e")
EMERALD_LT = rgb("#4ade80")
EMERALD_BG = rgb("#0d291e")
EMERALD_BD = rgb("#166534")
AMBER = rgb("#f59e0b")
AMBER_LT = rgb("#fbbf24")
AMBER_BG = rgb("#2c200b")
AMBER_BD = rgb("#78480c")
PURPLE = rgb("#a78bfa")
PURPLE_BG = rgb("#1f1636")
PURPLE_BD = rgb("#5b3ea8")
ROSE = rgb("#f87171")
ROSE_BG = rgb("#2d1216")
ROSE_BD = rgb("#7f1d1d")


class Fonts:
    def __init__(self) -> None:
        self._cache: Dict[Tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

    def get(self, role: str, size: float) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        px = max(10, int(round(size * SCALE)))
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


def S(v: float) -> int:
    return int(round(v * SCALE))


def make_canvas() -> Tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (SW, SH), BG)
    draw = ImageDraw.Draw(img)
    # Subtle dot grid
    step = S(24)
    for y in range(step, SH, step):
        for x in range(step, SW, step):
            draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=DOT)
    # Outer frame
    draw.rounded_rectangle(
        (S(14), S(14), SW - S(14), SH - S(14)),
        radius=S(16),
        outline=BORDER,
        width=S(1.5),
    )
    return img, draw


def text_size(draw: ImageDraw.ImageDraw, text: str, font) -> Tuple[float, float]:
    bb = draw.textbbox((0, 0), text, font=font)
    return (bb[2] - bb[0]) / SCALE, (bb[3] - bb[1]) / SCALE


def draw_text_centered(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    font,
    fill: Tuple[int, int, int],
) -> None:
    draw.text((S(cx), S(cy)), text, font=font, fill=fill, anchor="mm")


def draw_badge(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    font,
    fg: Tuple[int, int, int],
    bg: Tuple[int, int, int],
    bd: Tuple[int, int, int],
    pad_x: float = 10,
    pad_y: float = 5,
    centered: bool = False,
) -> float:
    tw, th = text_size(draw, text, font)
    bw = tw + 2 * pad_x
    bh = th + 2 * pad_y
    x1 = x - bw / 2 if centered else x
    y1 = y - bh / 2 if centered else y
    draw.rounded_rectangle(
        (S(x1), S(y1), S(x1 + bw), S(y1 + bh)),
        radius=S(bh / 2),
        fill=bg,
        outline=bd,
        width=S(1.2),
    )
    draw.text((S(x1 + bw / 2), S(y1 + bh / 2)), text, font=font, fill=fg, anchor="mm")
    return bw


def draw_polyline_arrow(
    draw: ImageDraw.ImageDraw,
    pts: Sequence[Tuple[float, float]],
    color: Tuple[int, int, int],
    width: float = 2.6,
    head_len: float = 11.0,
    head_w: float = 6.0,
    dashed: bool = False,
) -> None:
    spts = [(S(x), S(y)) for x, y in pts]
    if not dashed:
        draw.line(spts, fill=color, width=S(width), joint="curve")
    else:
        dash = S(10)
        gap = S(7)
        for (x1, y1), (x2, y2) in zip(spts[:-1], spts[1:]):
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
                    width=S(width),
                )
                pos += dash + gap

    # Arrowhead on final segment
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    ang = math.atan2(y2 - y1, x2 - x1)
    p_tip = (S(x2), S(y2))
    p_left = (
        S(x2 - head_len * math.cos(ang) + head_w * math.sin(ang)),
        S(y2 - head_len * math.sin(ang) - head_w * math.cos(ang)),
    )
    p_right = (
        S(x2 - head_len * math.cos(ang) - head_w * math.sin(ang)),
        S(y2 - head_len * math.sin(ang) + head_w * math.cos(ang)),
    )
    draw.polygon([p_tip, p_left, p_right], fill=color)


def draw_edge_pill(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    font,
    fg: Tuple[int, int, int],
    bd: Tuple[int, int, int],
) -> None:
    tw, th = text_size(draw, text, font)
    pw, ph = tw + 14, th + 8
    draw.rounded_rectangle(
        (S(cx - pw / 2), S(cy - ph / 2), S(cx + pw / 2), S(cy + ph / 2)),
        radius=S(6),
        fill=BG,
        outline=bd,
        width=S(1.1),
    )
    draw.text((S(cx), S(cy)), text, font=font, fill=fg, anchor="mm")


# ---------------------------------------------------------------------------
# Visual 1: Clean 7-Node StateGraph Architecture Diagram
# ---------------------------------------------------------------------------
def build_architecture_diagram(fonts: Fonts) -> Path:
    img, draw = make_canvas()

    # Header
    draw.text(
        (S(52), S(46)),
        "Self-Reflective Agentic RAG — 7-Node LangGraph Architecture",
        font=fonts.get("bold", 28),
        fill=TXT,
    )
    draw.text(
        (S(52), S(84)),
        "100% Local on Apple Silicon (M2, 16 GB)  ·  Hot-Swappable Qwen2.5-3B Multi-LoRA Control Plane + 7B Hybrid Synthesis + 8K NLI Grounding",
        font=fonts.get("regular", 14.5),
        fill=TXT_SEC,
    )

    # Top-right architecture pills
    draw_badge(draw, 1285, 50, "7 Live Nodes · Bounded Cycles", fonts.get("medium", 12), CYAN, CYAN_BG, CYAN_BD)

    # Helper to draw a node card
    def draw_node(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        title: str,
        node_id: str,
        lines: Sequence[str],
        accent: Tuple[int, int, int],
        fill: Tuple[int, int, int] = PANEL,
        badge: str = "",
        badge_fg: Tuple[int, int, int] = CYAN,
        badge_bg: Tuple[int, int, int] = CYAN_BG,
        badge_bd: Tuple[int, int, int] = CYAN_BD,
    ) -> None:
        # Card background & colored top bar
        draw.rounded_rectangle(
            (S(x1), S(y1), S(x2), S(y2)),
            radius=S(12),
            fill=fill,
            outline=accent,
            width=S(1.8),
        )
        # Left accent stripe
        draw.rounded_rectangle(
            (S(x1 + 3), S(y1 + 12), S(x1 + 7.5), S(y2 - 12)),
            radius=S(2.5),
            fill=accent,
        )
        draw.text((S(x1 + 20), S(y1 + 16)), title, font=fonts.get("bold", 16), fill=TXT)
        draw.text((S(x1 + 20), S(y1 + 39)), node_id, font=fonts.get("mono", 11.5), fill=accent)
        if badge:
            tw, _ = text_size(draw, badge, fonts.get("mono_bold", 10.5))
            draw_badge(
                draw,
                x2 - tw - 30,
                y1 + 14,
                badge,
                fonts.get("mono_bold", 10.5),
                badge_fg,
                badge_bg,
                badge_bd,
                pad_x=8,
                pad_y=3.5,
            )
        ly = y1 + 64
        for ln in lines:
            draw.text((S(x1 + 20), S(ly)), ln, font=fonts.get("regular", 12.5), fill=TXT_SEC)
            ly += 20

    # --- Row 1: Main Forward Pipeline (y = 175..335) ---
    # Start Pill
    draw.rounded_rectangle(
        (S(52), S(228), S(178), S(284)),
        radius=S(28),
        fill=CYAN_BG,
        outline=CYAN,
        width=S(2),
    )
    draw_text_centered(draw, 115, 256, "User Query", fonts.get("bold", 15), TXT)

    # Node 1: Decompose
    draw_node(
        220, 178, 520, 334,
        "1. Query Planner",
        "decompose_query_node",
        [
            "• Binary Router (single vs multi-part)",
            "• Pure Extractive Splitter (2–3 queries)",
            "• Preserves citations, 0 hallucinated arts",
        ],
        accent=PURPLE,
        badge="3B LoRA #0,#1",
        badge_fg=PURPLE,
        badge_bg=PURPLE_BG,
        badge_bd=PURPLE_BD,
    )

    # Node 2: Retrieve
    draw_node(
        575, 178, 885, 334,
        "2. Hybrid Retrieval",
        "retrieve_node",
        [
            "• Qdrant Dense (nomic-embed) + BM25 RRF",
            "• Auto-Catalog soft document filtering",
            "• Concurrent per-sub-query Top-K fetch",
        ],
        accent=CYAN,
        badge="Qdrant RRF",
        badge_fg=CYAN,
        badge_bg=CYAN_BG,
        badge_bd=CYAN_BD,
    )

    # Node 3: Grade Retrieval
    draw_node(
        940, 178, 1255, 334,
        "3. Rerank & Balance",
        "grade_retrieval_node",
        [
            "• FlashRank MiniLM-L-12-v2 (header-aware)",
            "• Balanced sub-query slots (Top-8 chunks)",
            "• Min score floor + OOD relevance gate",
        ],
        accent=CYAN,
        badge="FlashRank",
        badge_fg=CYAN,
        badge_bg=CYAN_BG,
        badge_bd=CYAN_BD,
    )

    # --- Row 2: Generation & Verification (y = 435..595) ---
    # Node 4: Generate
    draw_node(
        940, 440, 1255, 596,
        "4. Grounded Synthesis",
        "generate_node",
        [
            "• Hybrid: qwen2.5:7b-instruct (Ollama)",
            "• Or Full 3B: LoRA #3 (llama-server)",
            "• Reading-order context + retry feedback",
        ],
        accent=EMERALD,
        badge="7B / 3B #3",
        badge_fg=EMERALD_LT,
        badge_bg=EMERALD_BG,
        badge_bd=EMERALD_BD,
    )

    # Node 5: Grade Hallucination
    draw_node(
        470, 440, 825, 596,
        "5. Hallucination Verifier",
        "grade_hallucination_node",
        [
            "• ModernBERT-large-nli (8K sliding window)",
            "• Whole-answer entailment & contradiction",
            "• Detects partial missing multi-part context",
        ],
        accent=AMBER,
        badge="NLI 8K",
        badge_fg=AMBER_LT,
        badge_bg=AMBER_BG,
        badge_bd=AMBER_BD,
    )

    # Node 6: Reflect Missing Context (Left-middle)
    draw_node(
        52, 440, 390, 596,
        "6. Missing-Context Reflector",
        "reflect_missing_context_node",
        [
            "• Emits 1–2 targeted follow-up queries",
            "• Fast-exit [] when no info is missing",
            "• Retains top-4 docs for merged rerank",
        ],
        accent=PURPLE,
        badge="3B LoRA #2",
        badge_fg=PURPLE,
        badge_bg=PURPLE_BG,
        badge_bd=PURPLE_BD,
    )

    # Node 7: Fallback (Right-middle)
    draw_node(
        1305, 300, 1548, 456,
        "7. Fallback",
        "fallback_node",
        [
            "• Zero-LLM OOD cutoff",
            "• Safe abstention when",
            "  NLI retries exhaust",
        ],
        accent=ROSE,
        fill=SUBCARD,
        badge="Deterministic",
        badge_fg=ROSE,
        badge_bg=ROSE_BG,
        badge_bd=ROSE_BD,
    )

    # Terminal Pill: Verified Answer (END)
    draw.rounded_rectangle(
        (S(565), S(682), S(730), S(742)),
        radius=S(30),
        fill=EMERALD_BG,
        outline=EMERALD,
        width=S(2.2),
    )
    draw_text_centered(draw, 647.5, 712, "Verified Answer", fonts.get("bold", 15), EMERALD_LT)

    # Terminal Pill: Safe Abstention (END)
    draw.rounded_rectangle(
        (S(1372), S(548), S(1542), S(604)),
        radius=S(28),
        fill=ROSE_BG,
        outline=ROSE,
        width=S(2),
    )
    draw_text_centered(draw, 1457, 576, "END (Fallback)", fonts.get("bold", 14), ROSE)

    # --- Directed Edges ---
    ef = fonts.get("medium", 11.5)

    # User Query -> Decompose
    draw_polyline_arrow(draw, [(178, 256), (220, 256)], CYAN)
    # Decompose -> Retrieve
    draw_polyline_arrow(draw, [(520, 256), (575, 256)], CYAN)
    # Retrieve -> Grade Retrieval
    draw_polyline_arrow(draw, [(885, 256), (940, 256)], CYAN)

    # Grade Retrieval -> Generate (relevant >= 1)
    draw_polyline_arrow(draw, [(1097.5, 334), (1097.5, 440)], EMERALD)
    draw_edge_pill(draw, 1097.5, 386, "relevant docs >= 1", ef, EMERALD_LT, EMERALD_BD)

    # Grade Retrieval -> Fallback (0 docs passed -> instant deterministic cutoff)
    draw_polyline_arrow(draw, [(1255, 256), (1426.5, 256), (1426.5, 300)], ROSE)
    draw_edge_pill(draw, 1384, 256, "0 passed (OOD)", ef, ROSE, ROSE_BD)

    # Generate -> Grade Hallucination
    draw_polyline_arrow(draw, [(940, 502), (825, 502)], EMERALD)

    # Grade Hallucination -> Generate (Hallucination retry < 2)
    draw_polyline_arrow(draw, [(825, 558), (940, 558)], AMBER, dashed=True)
    draw_edge_pill(draw, 882.5, 580, "retry < 2", ef, AMBER_LT, AMBER_BD)

    # Grade Hallucination -> Verified Answer (grounded / clean refusal)
    draw_polyline_arrow(draw, [(647.5, 596), (647.5, 682)], EMERALD)
    draw_edge_pill(draw, 647.5, 638, "grounded / clean refusal", ef, EMERALD_LT, EMERALD_BD)

    # Grade Hallucination -> Fallback (retries exhausted, cleanly left of END pill)
    draw_polyline_arrow(
        draw,
        [(775, 596), (775, 650), (1336, 650), (1336, 456)],
        ROSE,
        dashed=True,
    )
    draw_edge_pill(draw, 1090, 650, "hallucination retries exhausted (cap = 2)", ef, ROSE, ROSE_BD)

    # Fallback -> END
    draw_polyline_arrow(draw, [(1457, 456), (1457, 548)], ROSE)

    # Grade Hallucination -> Reflect (missing context & reflect < 1)
    draw_polyline_arrow(draw, [(470, 502), (390, 502)], PURPLE)
    draw_edge_pill(draw, 430, 476, "missing info", ef, PURPLE, PURPLE_BD)

    # Reflect -> Grade Hallucination (fast-exit [])
    draw_polyline_arrow(draw, [(390, 558), (470, 558)], TXT_SEC, dashed=True)
    draw_edge_pill(draw, 430, 580, "empty []", ef, TXT_SEC, BORDER)

    # Reflect -> Retrieve (follow-up search loop up and over)
    draw_polyline_arrow(
        draw,
        [(185, 440), (185, 386), (730, 386), (730, 334)],
        PURPLE,
        dashed=True,
    )
    draw_edge_pill(draw, 455, 386, "targeted follow-up queries (budget = 1)", ef, PURPLE, PURPLE_BD)

    # --- Bottom Legend / Shared Multi-LoRA Serving Strip ---
    draw.rounded_rectangle(
        (S(52), S(782), S(1548), S(858)),
        radius=S(12),
        fill=SUBCARD,
        outline=BORDER_SUB,
        width=S(1.2),
    )
    draw.text(
        (S(74), S(802)),
        "Shared Multi-LoRA Serving (llama-server)",
        font=fonts.get("bold", 14),
        fill=TXT,
    )
    draw.text(
        (S(74), S(824)),
        "1 shared Qwen2.5-3B Q4_K_M base (~1.8 GB) + 4 hot-swappable QLoRA (r=16) adapters: #0 Router (29.9 MB) · #1 Splitter (29.9 MB) · #2 Reflector (29.9 MB) · #3 Generator (59.9 MB)",
        font=fonts.get("regular", 13),
        fill=TXT_SEC,
    )

    # Legend dots on right of bottom strip
    lx = 1196
    for label, col in [("Main Flow", EMERALD), ("Multi-LoRA", PURPLE), ("Retry Loop", AMBER), ("Fallback", ROSE)]:
        draw.ellipse((S(lx), S(803), S(lx + 10), S(813)), fill=col)
        draw.text((S(lx + 16), S(799)), label, font=fonts.get("medium", 11.5), fill=TXT_SEC)
        lx += 86

    out_path = ASSETS_DIR / "architecture_7node.png"
    img.resize((W, H), Image.Resampling.LANCZOS).save(out_path, "PNG", optimize=True)
    return out_path


# ---------------------------------------------------------------------------
# Visual 2: blind_legal_50 3-Arm Unseen EU Law Benchmark Chart
# ---------------------------------------------------------------------------
def build_benchmark_chart(fonts: Fonts) -> Path:
    data = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    s = data["summary"]
    naive = s["naive_7b"]
    full3b = s["v4_2_4adapter_3b"]
    hybrid = s["v4_2_hybrid_3b7b"]

    img, draw = make_canvas()

    # Header
    draw.text(
        (S(52), S(42)),
        "Unseen EU Law Generalization Benchmark (n = 50, Zero Training Overlap)",
        font=fonts.get("bold", 27),
        fill=TXT,
    )
    draw.text(
        (S(52), S(78)),
        "EU Digital Services Act (102 pp.) + EU Data Act (71 pp.)  ·  Same Qdrant Index  ·  3 Parallel Blind LLM Judges (Randomized Arm A/B/C)",
        font=fonts.get("regular", 14),
        fill=TXT_SEC,
    )

    # Legend row
    legend_items = [
        ("Naive RAG (7B)", SLATE, SLATE_LT),
        ("Full 3B Multi-LoRA (4 Adapters)", CYAN, CYAN),
        ("Hybrid (3B LoRA Control + 7B Gen)", EMERALD, EMERALD_LT),
    ]
    lx = 52.0
    ly = 114.0
    for label, box_col, txt_col in legend_items:
        draw.rounded_rectangle((S(lx), S(ly + 2), S(lx + 16), S(ly + 18)), radius=S(4), fill=box_col)
        draw.text((S(lx + 24), S(ly)), label, font=fonts.get("medium", 13.5), fill=txt_col)
        tw, _ = text_size(draw, label, fonts.get("medium", 13.5))
        lx += tw + 56

    # Top KPI Strip (4 compact cards, y = 148..236)
    kpis = [
        (
            "Hallucination / Errors (n=50)",
            f"{hybrid['overall_wrong_pct']:.1f}%",
            f"vs {naive['overall_wrong_pct']:.1f}% Naive (-58.3%)",
            EMERALD_LT,
            EMERALD_BG,
            EMERALD_BD,
        ),
        (
            "Precision When Answering",
            f"{hybrid['precision_useful_when_answered_pct']:.1f}%",
            f"vs {naive['precision_useful_when_answered_pct']:.1f}% Naive (+17.7 pp)",
            EMERALD_LT,
            EMERALD_BG,
            EMERALD_BD,
        ),
        (
            "Cross-Doc Multi-Hop (n=8)",
            "75% · 0W",
            "vs Naive 25% (4W) · Full 3B 25% (4W)",
            CYAN,
            CYAN_BG,
            CYAN_BD,
        ),
        (
            "Zero-Shot Retrieval Dual-Hit",
            "100% (8/8)",
            "vs Naive 62.5% (5/8) · Target Hit 42/42",
            PURPLE,
            PURPLE_BG,
            PURPLE_BD,
        ),
    ]
    kw = 356.0
    kgap = 24.0
    for i, (k_title, k_val, k_sub, fg, bg, bd) in enumerate(kpis):
        x1 = 52.0 + i * (kw + kgap)
        y1 = 148.0
        draw.rounded_rectangle(
            (S(x1), S(y1), S(x1 + kw), S(y1 + 88)),
            radius=S(12),
            fill=bg,
            outline=bd,
            width=S(1.4),
        )
        draw.text((S(x1 + 18), S(y1 + 12)), k_title, font=fonts.get("medium", 12), fill=TXT_SEC)
        draw.text((S(x1 + 18), S(y1 + 33)), k_val, font=fonts.get("bold", 24), fill=fg)
        draw.text((S(x1 + 18), S(y1 + 65)), k_sub, font=fonts.get("regular", 11.5), fill=TXT_SEC)

    # -----------------------------------------------------------------------
    # Left Panel: Headline Metrics Grouped Bars (x = 52..786, y = 258..768)
    # -----------------------------------------------------------------------
    px1, py1, px2, py2 = 52.0, 258.0, 786.0, 768.0
    draw.rounded_rectangle((S(px1), S(py1), S(px2), S(py2)), radius=S(14), fill=PANEL, outline=BORDER, width=S(1.4))
    draw.text((S(px1 + 22), S(py1 + 18)), "Core Reliability & Retrieval Metrics (%)", font=fonts.get("bold", 17), fill=TXT)
    draw.text(
        (S(px1 + 22), S(py1 + 42)),
        "Higher is better except Wrong / Hallucinated (lower is better)",
        font=fonts.get("regular", 12),
        fill=TXT_MUTED,
    )

    left_metrics = [
        (
            "Wrong / Hallucinated\n(n=50, lower better)",
            naive["overall_wrong_pct"],
            full3b["overall_wrong_pct"],
            hybrid["overall_wrong_pct"],
            True,
        ),
        (
            "Useful Legal Answers\n(n=42 answerable)",
            naive["answerable_useful_pct"],
            full3b["answerable_useful_pct"],
            hybrid["answerable_useful_pct"],
            False,
        ),
        (
            "Precision When\nAnswering",
            naive["precision_useful_when_answered_pct"],
            full3b["precision_useful_when_answered_pct"],
            hybrid["precision_useful_when_answered_pct"],
            False,
        ),
        (
            "Target Doc Hit\n(n=42)",
            92.9,
            100.0,
            100.0,
            False,
        ),
        (
            "Cross-Doc Dual-Hit\n(n=8, DSA+Data Act)",
            62.5,
            100.0,
            100.0,
            False,
        ),
    ]

    # Plot area inside Left Panel (horizontal grouped bars for crisp readability)
    label_x = px1 + 22
    bar_x0 = px1 + 206
    bar_max_w = 452.0
    row_top = py1 + 76
    row_h = 77.0
    bh = 16.0
    bgap = 3.5

    # Vertical gridlines at 0, 25, 50, 75, 100
    for pct in (0, 25, 50, 75, 100):
        gx = bar_x0 + bar_max_w * (pct / 100.0)
        draw.line([(S(gx), S(row_top - 6)), (S(gx), S(py2 - 44))], fill=GRID, width=S(1))
        draw.text((S(gx), S(py2 - 28)), f"{pct}%", font=fonts.get("mono", 10.5), fill=TXT_MUTED, anchor="mm")

    for idx, (lbl, v_n, v_3b, v_hyb, is_error) in enumerate(left_metrics):
        ry = row_top + idx * row_h
        # Multi-line label
        l_lines = lbl.split("\n")
        draw.text((S(label_x), S(ry + 10)), l_lines[0], font=fonts.get("medium", 12.5), fill=TXT)
        if len(l_lines) > 1:
            draw.text((S(label_x), S(ry + 28)), l_lines[1], font=fonts.get("regular", 11), fill=TXT_MUTED)

        series = [
            (v_n, SLATE, SLATE_LT),
            (v_3b, CYAN, CYAN),
            (v_hyb, ROSE if is_error and v_hyb > 20 else EMERALD, EMERALD_LT),
        ]
        if is_error:
            # Keep color-consistent series bars, highlight Hybrid drop with green value
            series = [
                (v_n, SLATE, SLATE_LT),
                (v_3b, CYAN, CYAN),
                (v_hyb, EMERALD, EMERALD_LT),
            ]
        for j, (val, bcol, tcol) in enumerate(series):
            by = ry + j * (bh + bgap)
            bw = max(4.0, bar_max_w * (val / 100.0))
            draw.rounded_rectangle(
                (S(bar_x0), S(by), S(bar_x0 + bw), S(by + bh)),
                radius=S(4),
                fill=bcol,
            )
            val_str = f"{val:.1f}%"
            draw.text(
                (S(bar_x0 + bw + 8), S(by + bh / 2)),
                val_str,
                font=fonts.get("mono_bold", 11),
                fill=tcol,
                anchor="lm",
            )

    # -----------------------------------------------------------------------
    # Right Panel: Category Breakdown (x = 810..1548, y = 258..768)
    # -----------------------------------------------------------------------
    rx1, ry1, rx2, ry2 = 810.0, 258.0, 1548.0, 768.0
    draw.rounded_rectangle((S(rx1), S(ry1), S(rx2), S(ry2)), radius=S(14), fill=PANEL, outline=BORDER, width=S(1.4))
    draw.text(
        (S(rx1 + 22), S(ry1 + 18)),
        "Useful Rate by Query Category (with Error Counts)",
        font=fonts.get("bold", 17),
        fill=TXT,
    )
    draw.text(
        (S(rx1 + 22), S(ry1 + 42)),
        "Shows clean separation between 3B control/factoid speed vs 7B multi-hop synthesis",
        font=fonts.get("regular", 12),
        fill=TXT_MUTED,
    )

    def slice_useful_pct(arm_dict: dict, key: str) -> Tuple[float, int]:
        sl = arm_dict["by_slice"][key]
        useful = sl["FULL"] + sl["PARTIAL"]
        return 100.0 * useful / sl["n"], sl["WRONG"]

    categories = [
        ("Direct Factoid\n(n=10)", "direct_factoid"),
        ("No-Citation Paraphrase\n(n=8, 0 article nos.)", "no_citation_paraphrase"),
        ("Intra-Doc Multi-Hop\n(n=8)", "intra_doc_multihop"),
        ("Cross-Doc Multi-Hop\n(n=8, DSA <-> Data Act)", "cross_doc_multihop"),
        ("False Premise*\n(n=8, Sycophancy)", "false_premise"),
    ]

    r_label_x = rx1 + 22
    r_bar_x0 = rx1 + 214
    r_bar_max_w = 408.0
    r_row_top = ry1 + 76

    for pct in (0, 25, 50, 75, 100):
        gx = r_bar_x0 + r_bar_max_w * (pct / 100.0)
        draw.line([(S(gx), S(r_row_top - 6)), (S(gx), S(ry2 - 58))], fill=GRID, width=S(1))
        draw.text((S(gx), S(ry2 - 44)), f"{pct}%", font=fonts.get("mono", 10.5), fill=TXT_MUTED, anchor="mm")

    for idx, (clbl, ckey) in enumerate(categories):
        ry = r_row_top + idx * row_h
        c_lines = clbl.split("\n")
        draw.text((S(r_label_x), S(ry + 8)), c_lines[0], font=fonts.get("medium", 12.5), fill=TXT)
        if len(c_lines) > 1:
            draw.text((S(r_label_x), S(ry + 26)), c_lines[1], font=fonts.get("regular", 11), fill=TXT_MUTED)

        u_n, w_n = slice_useful_pct(naive, ckey)
        u_3b, w_3b = slice_useful_pct(full3b, ckey)
        u_hyb, w_hyb = slice_useful_pct(hybrid, ckey)

        for j, (val, wrongs, bcol, tcol) in enumerate(
            [
                (u_n, w_n, SLATE, SLATE_LT),
                (u_3b, w_3b, CYAN, CYAN),
                (u_hyb, w_hyb, EMERALD, EMERALD_LT),
            ]
        ):
            by = ry + j * (bh + bgap)
            bw = max(4.0, r_bar_max_w * (val / 100.0))
            draw.rounded_rectangle(
                (S(r_bar_x0), S(by), S(r_bar_x0 + bw), S(by + bh)),
                radius=S(4),
                fill=bcol,
            )
            tag = f"{int(val + 0.5)}% ({wrongs}W)"
            draw.text(
                (S(r_bar_x0 + bw + 8), S(by + bh / 2)),
                tag,
                font=fonts.get("mono_bold", 10.5),
                fill=tcol,
                anchor="lm",
            )

    draw.text(
        (S(rx1 + 22), S(ry2 - 22)),
        "*False Premise: Hybrid avoided sycophancy (5/8 safe fallback), exposing whole-answer NLI over-conservatism.",
        font=fonts.get("regular", 11),
        fill=AMBER_LT,
    )

    # -----------------------------------------------------------------------
    # Bottom Strip: Runtime Latency & Fallback Safety Summary (y = 788..862)
    # -----------------------------------------------------------------------
    draw.rounded_rectangle(
        (S(52), S(788), S(1548), S(862)),
        radius=S(12),
        fill=SUBCARD,
        outline=BORDER_SUB,
        width=S(1.2),
    )
    draw.text((S(74), S(804)), "Latency & Safety Summary (Apple Silicon M2, 16 GB)", font=fonts.get("bold", 13.5), fill=TXT)
    draw.text(
        (S(74), S(828)),
        f"Mean Latency / Query:   Full 3B Multi-LoRA {full3b['mean_latency_sec']:.2f}s (fastest, beats Naive 7B on direct factoids 6F vs 3F)   ·   Naive 7B {naive['mean_latency_sec']:.2f}s   ·   Hybrid 3B+7B {hybrid['mean_latency_sec']:.2f}s",
        font=fonts.get("regular", 12.5),
        fill=TXT_SEC,
    )
    badge_txt = "Fallback / OOD Safety: 8/8 (100%)"
    btw, _ = text_size(draw, badge_txt, fonts.get("mono_bold", 11))
    draw_badge(
        draw,
        1528 - btw - 20,
        812,
        badge_txt,
        fonts.get("mono_bold", 11),
        EMERALD_LT,
        EMERALD_BG,
        EMERALD_BD,
        pad_x=10,
        pad_y=5,
    )

    out_path = ASSETS_DIR / "blind_legal_50_benchmark.png"
    img.resize((W, H), Image.Resampling.LANCZOS).save(out_path, "PNG", optimize=True)
    return out_path


def main() -> None:
    fonts = Fonts()
    p1 = build_architecture_diagram(fonts)
    p2 = build_benchmark_chart(fonts)
    print(f"Generated: {p1} ({p1.stat().st_size / 1024:.1f} KB)")
    print(f"Generated: {p2} ({p2.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
