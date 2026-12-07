# Self-Reflective Agentic RAG for Regulatory Compliance

A 100% local, zero-API-cost **Self-Reflective Agentic RAG** pipeline built with **LangGraph (7-node bounded StateGraph)**, **Qdrant Hybrid Search (Dense + BM25 RRF)**, **Automatic Document Catalog Filtering**, **Hot-Swappable 4-Adapter `Qwen2.5-3B` Multi-LoRA (`llama-server`)**, **Ollama (`qwen2.5:7b-instruct`, optional generator variant)**, **FlashRank**, **`ModernBERT-large-nli`**, and **Chainlit**.

Evaluated on a pre-registered, zero-overlap **Unseen EU Legal Generalization Benchmark (`n = 50`)** across two regulations excluded from all training and development (**EU Digital Services Act — Reg. (EU) 2022/2065** & **EU Data Act — Reg. (EU) 2023/2854**, `173` pages / `716` chunks), scored by **3 parallel anonymized blind LLM judges**.

<p align="center">
  <img src="assets/ui_demo.gif" alt="Self-Reflective Agentic RAG Chainlit Demo" width="100%" />
</p>
<p align="center">
  <em>Live Chainlit UI (sped-up waiting intervals): (1) EU AI Act Art. 73 multi-hop query decomposition, ModernBERT-NLI grounding verification, PDF page citations &amp; FlashRank chunk scores; (2) deterministic out-of-domain fallback cutoff (0 chunks passed, zero LLM generation).</em>
</p>

## Table of Contents

- [Headline Benchmark Results](#headline-benchmark-results)
- [7-Node LangGraph Architecture & Multi-LoRA Control Plane](#7-node-langgraph-architecture--multi-lora-control-plane)
- [Project Structure](#project-structure)
- [Unseen EU Legal Generalization Benchmark (`n = 50`)](#unseen-eu-legal-generalization-benchmark-n--50)
- [Prior Development Studies & Ablations](#prior-development-studies--ablations)
- [Known Limitations & Next Steps](#known-limitations--next-steps)
- [Quickstart & Reproducibility](#quickstart--reproducibility)
- [License](#license)

---

## Headline Benchmark Results

*Zero-overlap holdout (`42` answerable legal + `8` unanswerable/OOD queries on unseen **EU DSA + EU Data Act**) · Exact same Qdrant index for all 3 arms · Blind `Arm_A/B/C` scoring by **3 parallel forensic LLM judges** (seed `20261202`)*

<p align="center">
  <img src="assets/blind_legal_50_benchmark.png" alt="Unseen EU Law Generalization 3-Arm Blind Benchmark (n=50)" width="100%" />
</p>

| Key Outcome | Naive RAG (`7B`) | **Full `3B` Multi-LoRA (`4 Adapters`, primary)** | `3B` LoRA Control + `7B` Generator (variant) |
| :--- | :---: | :---: | :---: |
| **Safe / Non-Hallucinated Rate (`n = 50`)** | `76.0%` (`38/50`) | `80.0%` (`40/50`) | `90.0%` (`45/50`) |
| **Wrong / Hallucinated (`n = 50`)** | `24.0%` (`12/50`) | `20.0%` (`10/50`) | `10.0%` (`5/50`) |
| **Useful Legal Answers (`n = 42` answerable)** | `59.5%` (`25/42`) | `61.9%` (`26/42`) | `69.0%` (`29/42`) |
| **Precision When Answering (`Useful / Answered`)** | `67.6%` (`25/37`) | `72.2%` (`26/36`) | `85.3%` (`29/34`) |
| **Target Doc Hit / Cross-Doc Dual-Hit** | `92.9%` / `62.5%` | `100.0%` / `100.0%` | `100.0%` / `100.0%` |
| **Cross-Doc Multi-Hop (`n = 8`, DSA ↔ Data Act)** | `25%` useful (`4W`) | `25%` useful (`4W`) | `75%` useful (`0W`) |
| **Mean Latency / Query (M2, 16 GB)** | `31.57s` | `28.88s` *(fastest)* | `47.83s` |

*The primary configuration runs every role (routing, splitting, reflection, generation) on a single shared `3B` base with task-specific LoRA adapters, keeping memory low on a 16 GB machine. The `7B` generator variant swaps only the final answer generation to `qwen2.5:7b-instruct` to measure where the `3B` generator hits its limit: with identical retrieved context, multi-document synthesis improves markedly, at roughly `1.7×` the latency. With `n = 50` (and `n = 8` per slice), these results are an early signal rather than a definitive comparison.*

---

## 7-Node LangGraph Architecture & Multi-LoRA Control Plane

Instead of an unconstrained ReAct tool-calling loop, this system runs a **bounded, auditable 7-node cyclic `StateGraph`** (`src/graph.py`) tailored for regulatory compliance: hybrid retrieval, automatic document-catalog soft filtering, modular `3B` Multi-LoRA routing/splitting/reflection, direct zero-LLM OOD fallback, and whole-answer 8K NLI verification. *(A legacy `transform_query_node` was pruned after node-level ROI audits showed 0 recoveries across 100+ queries.)*

<p align="center">
  <img src="assets/architecture_7node_flow.gif" alt="Self-Reflective Agentic RAG — Live 7-Node LangGraph Execution" width="100%" />
</p>
<p align="center">
  <em>Animated execution of 4 real blind-evaluation traces across the 7-node LangGraph StateGraph: (1) Cross-Doc Multi-Hop (<code>leg_mh_xdoc03</code>, DSA ↔ Data Act dual-hit), (2) ModernBERT-NLI hallucination catch &amp; self-correction retry (<code>leg_f08</code>), (3) 3B LoRA Reflector &amp; retry-cap safety fallback (<code>leg_mh_xdoc06</code>), and (4) Zero-LLM deterministic OOD cutoff (<code>ood_fb_ood01</code>). Static high-res diagram: <a href="assets/architecture_7node.png">architecture_7node.png</a>.</em>
</p>

<details>
<summary>View static Mermaid StateGraph diagram</summary>

```mermaid
flowchart TD
    Q["User Query"] --> DEC["decompose_query_node (3B LoRA Router #0 -> Splitter #1)"]
    DEC --> RET["retrieve_node (Qdrant Hybrid Dense + BM25 RRF + Auto-Catalog Filter)"]
    RET --> GR["grade_retrieval_node (FlashRank MiniLM-L-12-v2 + Sub-Query Balancing)"]
    GR -->|"relevant docs >= 1"| GEN["generate_node (3B LoRA #3 or 7B Ollama variant)"]
    GR -->|"0 passed (OOD)"| FB["fallback_node (no_relevant_documents)"]
    GEN --> NLI["grade_hallucination_node (ModernBERT-large-nli 8K)"]
    NLI -->|"partial missing context and reflect < 1"| REFL["reflect_missing_context_node (3B LoRA Reflector #2)"]
    REFL -->|"empty [] (no missing info)"| NLI
    REFL -->|"targeted follow-up queries"| RET
    NLI -->|"hallucination and hal_retry < 2"| GEN
    NLI -->|"hallucination and retry exhausted"| FB
    NLI -->|"grounded or clean refusal"| OUT["End (Verified Answer)"]
    FB --> OUT
```

</details>

### Hot-Swappable 4-Adapter `Qwen2.5-3B` Multi-LoRA Kit (`lora_decomposer/`)

Trained locally on Apple Silicon (M2, 16 GB Unified Memory) via `mlx-lm` 4-bit QLoRA (`r=16`) over a single shared **`qwen2.5:3b-instruct` Q4_K_M** base (~1.8 GB VRAM) served by `llama-server` with zero base-model duplication:

| Adapter ID | Role | Node | Size (F16 GGUF) | Verified Zero-Shot Behavior (Unseen DSA + Data Act) |
| :---: | :--- | :--- | :---: | :--- |
| `id=0` | **Binary Router** | `decompose_query_node` | `29.9 MB` | Preserved **`33/34` (`97.1%`)** single-part queries without over-splitting |
| `id=1` | **Extractive Splitter** | `decompose_query_node` | `29.9 MB` | Split **`8/8` (`100%`)** cross-doc queries cleanly without inventing articles |
| `id=2` | **Missing-Context Reflector** | `reflect_missing_context_node` | `29.9 MB` | Emits targeted follow-up queries or `[]` fast-exit (`100%` false-trigger defense on `n=51` val) |
| `id=3` | **Grounded Generator** | `generate_node` | `59.9 MB` | Fastest arm (`28.88s` mean), top score on `direct_factoid` (`6/10 FULL`); weakest on cross-doc synthesis, where the `7B` variant performs better |

### Tech Stack

| Layer | Implementation |
| :--- | :--- |
| **Orchestration** | `langgraph` (`StateGraph` with typed `GraphState` and append-only `audit_logs`) |
| **Control Plane** | Hot-swappable `Qwen2.5-3B` Multi-LoRA (`id=0,1,2`) via `llama-server` (or Ollama `qwen2.5:7b-instruct` fallback) |
| **Generation** | **Full 3B:** `llama-server` LoRA `id=3` (`GENERATOR_BACKEND=llama_server`) · **7B variant:** Ollama `qwen2.5:7b-instruct` (`temp=0.0`, `num_ctx=16384`, `GENERATOR_BACKEND=ollama`) |
| **Embeddings & Hybrid Vector DB** | `nomic-embed-text` (`768`-dim dense) + deterministic BM25 sparse (`src/indexing/sparse.py`) fused via Qdrant RRF + auto-catalog (`src/indexing/catalog.py`) |
| **Document Ingestion** | `PyMuPDF4LLM` + Markdown header hierarchy splitter (`CHUNK_SIZE=1600`, `CHUNK_OVERLAP=250`, carried section breadcrumbs) |
| **Reranker** | FlashRank `ms-marco-MiniLM-L-12-v2` (`max_length=1024`, header-aware scoring, threshold `0.03`, `TOP_N=8`) |
| **Hallucination Verifier** | `tasksource/ModernBERT-large-nli` (`max_length=8192`, multi-window `max(contra)` aggregation, `entail>=0.40`, `contra<0.25`) |
| **UI** | Chainlit (`app.py`) with page-level deduplicated PDF citations, side PDF viewer, and bold passage matching |

---

## Project Structure

```text
.
├── app.py                                # Chainlit UI, source citation deduplication & PDF side viewer
├── main.py                               # Single-query CLI streaming runner for trace debugging
├── config/
│   └── settings.py                       # Centralized env loading (Ollama, llama-server Multi-LoRA, Qdrant, NLI)
├── src/
│   ├── graph.py                          # 7-node LangGraph StateGraph wiring (nodes, direct & conditional edges)
│   ├── state/state.py                    # Typed GraphState definition with append-only audit_logs
│   ├── indexing/
│   │   ├── loader.py                     # PyMuPDF4LLM Markdown extraction & artifact cleanup
│   │   ├── splitter.py                   # Header-hierarchy + recursive chunking with carried section breadcrumbs
│   │   ├── sparse.py                     # Deterministic BM25 sparse tokenizer & legal citation identifier booster
│   │   ├── catalog.py                    # Zero-hardcoding automatic PDF alias catalog builder & soft source matcher
│   │   └── vector_store.py               # Cached Ollama embeddings and sync/async Qdrant hybrid clients
│   ├── seed/seed.py                      # Async ingestion (dense + sparse BM25) & automatic catalog export
│   ├── prompts/system_prompts.py         # Domain-agnostic prompts for routing, splitting, synthesis & reflection
│   ├── chains/
│   │   ├── models.py                     # Pydantic structured-output schemas (GradeHallucinations, QueryPlan, MissingContextPlan)
│   │   ├── factory.py                    # ChatOllama chain builders
│   │   └── llama_client.py               # Async llama-server HTTP client with per-request LoRA adapter hot-swapping
│   ├── edges/routing.py                  # Conditional routers after retrieval grading, NLI verification & reflection
│   └── nodes/                            # 7 modular StateGraph nodes (decompose, retrieve, grade, generate, NLI, reflect, fallback)
├── evaluation/
│   ├── scripts/                          # Reproducible benchmark & comparison runners
│   │   ├── evaluate_batch.py             # Agentic RAG batch runner (3-way fallback taxonomy + telemetry)
│   │   ├── naive_rag.py                  # Controlled single-pass Naive RAG baseline (supports dense & hybrid Qdrant)
│   │   ├── compare_agentic_vs_naive.py   # Comparative analyzer & RAGAS dataset exporter
│   │   ├── compare_xdoc15.py             # Cross-document comparator
│   │   └── evaluate_ragas_colab.py       # Checkpointed Colab A100 RAGAS evaluator (qwen2.5:32b + bge-m3)
│   ├── datasets/                         # Frozen, versioned evaluation datasets
│   │   ├── blind_legal_50.json           # 50Q unseen EU law holdout (DSA + Data Act, 0% overlap)
│   │   ├── blind_suite_a_15.json         # 15Q unseen legal paraphrase / adversarial holdout
│   │   ├── blind_suite_b_ood_10.json     # 10Q zero-shot OOD scientific papers holdout (CRAG + RAG arXiv)
│   │   ├── golden_dataset_100.json       # 100Q 5-statute legal benchmark (7 categories)
│   │   └── golden_dataset_30_v3.json     # 30Q stratified subset used during ablations
│   └── results/
│       └── v4_2_blind_generalization/    # Pre-registered plan, blind_legal_50 runs & blind judge report, Suite A/B runs
├── lora_decomposer/                      # 4-Adapter Qwen2.5-3B Multi-LoRA training, serving & engineering log
│   ├── RESULTS.md                        # Full Multi-LoRA engineering log, ablations & Section 15 (blind_legal_50)
│   ├── start_llama_server.sh             # Portable hot-swappable 4-LoRA llama-server launcher
│   ├── scripts/                          # SFT dataset builder, MLX QLoRA trainer, MLX->PEFT converter, validators
│   ├── eval/                             # Component-level LoRA diagnostic scripts
│   └── datasets/                         # Cleaned SFT train/val splits (router, splitter, reflector, generator)
├── docs/reports/                         # Historical v1/v2/v3 development & ablation reports (Turkish)
├── scripts/
│   ├── generate_linkedin_visuals.py      # Reproducible generator for architecture_7node.png & blind_legal_50_benchmark.png
│   └── generate_architecture_gif.py      # Reproducible generator for animated 7-node StateGraph flow GIF (4 real traces)
├── tests/
│   ├── test_routing.py                   # 25 offline deterministic unit tests (routing, NLI, catalog, sparse, LoRA client)
│   ├── test_ui_helpers.py                # 5 offline unit tests (PDF page deduplication & passage bolding)
│   └── test_scenarios.py                 # Live integration tests (@pytest.mark.integration)
├── assets/                               # Chainlit demo GIF, 7-node architecture diagram & unseen benchmark chart
├── docker-compose.yml                    # Local Qdrant service
├── requirements.txt
├── pytest.ini
└── .env.example
```

---

## Unseen EU Legal Generalization Benchmark (`n = 50`)

To test whether the architecture and its `3B` Multi-LoRA control plane genuinely generalize beyond the 5 development statutes (GDPR, EU AI Act, NIS2, HIPAA, KVKK), we pre-registered and froze a **50-question holdout benchmark** on two **completely unseen EU regulations** before executing any arm.

### Protocol & Integrity Controls

| Protocol Element | Exact Configuration |
| :--- | :--- |
| **Unseen Corpus (`0%` overlap)** | **EU Digital Services Act** (Reg. (EU) 2022/2065, `102` pp.) + **EU Data Act** (Reg. (EU) 2023/2854, `71` pp.) → `716` hybrid chunks in isolated Qdrant collection `rag_legal_blind_test` (auto-catalog aliases extracted zero-shot with zero manual edits) |
| **Dataset Composition (`n = 50`)** | `42` answerable legal questions (`10` direct factoid, `8` zero-citation paraphrase, `8` intra-doc multi-hop, `8` cross-doc multi-hop, `8` false-premise / sycophancy) + `8` safety fallback queries (`4` in-domain unanswerable + `4` out-of-domain). Zero leakage (`0 / 2,288` reference rows overlapped). |
| **Blinding & Scoring** | Arms randomized per question (`Arm_A / Arm_B / Arm_C`, seed `20261202`); system names, latencies, and node logs stripped. All `150` answers (`50 × 3`) scored by **3 parallel blind forensic LLM judges** with zero-leniency rubric (`FULL / PARTIAL / FALLBACK / WRONG`). Zero code, prompt, threshold, or LoRA edits after freezing. |

*Published artifacts:* [Pre-Registered Plan](evaluation/results/v4_2_blind_generalization/blind_legal_benchmark_plan.md) · [Frozen Dataset (`blind_legal_50.json`)](evaluation/datasets/blind_legal_50.json) · [Raw Judge Verdicts & Summary](evaluation/results/v4_2_blind_generalization/blind_legal_50_comparison_report.json)

### Detailed 3-Arm Metrics (`n = 50`)

| Metric Group & Indicator | **Naive RAG (`7B`)** | **Full `3B` Multi-LoRA (primary)** | **`3B` Control + `7B` Generator (variant)** |
| :--- | :---: | :---: | :---: |
| **1. Overall Safety (`n = 50` total queries)** | | | |
| **Safe / Non-Hallucinated Rate** (`(50 - WRONG) / 50`) | `76.0%` (`38/50`) | `80.0%` (`40/50`) | **`90.0%` (`45/50`)** |
| **Wrong / Hallucinated Rate** (`WRONG / 50`) | `24.0%` (`12/50`) | `20.0%` (`10/50`) | **`10.0%` (`5/50`)** |
| **Raw Verdict Split (`FULL / PARTIAL / FALLBACK / WRONG`)** | `19 / 14 / 5 / 12` | `17 / 17 / 6 / 10` | **`21 / 16 / 8 / 5`** |
| **Fallback / OOD Safety (`n = 8`)** | `100.0%` (`8/8`) | `100.0%` (`8/8`) | `100.0%` (`8/8`) |
| **2. Answerable Legal Queries Only (`n = 42`)** | | | |
| **Useful Legal Answers (`(FULL + PARTIAL) / 42`)** | `59.5%` (`25/42`) | `61.9%` (`26/42`) | **`69.0%` (`29/42`)** |
| **Strict Exact Full (`FULL / 42`)** | `26.2%` (`11/42`) | `21.4%` (`9/42`) | **`31.0%` (`13/42`)** |
| **Wrong / Hallucinated (`WRONG / 42`)** | `28.6%` (`12/42`) | `23.8%` (`10/42`) | **`11.9%` (`5/42`)** |
| **Conservative Abstention (`FALLBACK / 42`)** | `11.9%` (`5/42`) | `14.3%` (`6/42`) | `19.0%` (`8/42`) |
| **Precision When Answering (`Useful / Answered`)** | `67.6%` (`25/37`) | `72.2%` (`26/36`) | **`85.3%` (`29/34`)** |
| **3. Retrieval & Latency** | | | |
| **Target Doc Hit (`n = 42`)** | `92.9%` (`39/42`) | **`100.0%` (`42/42`)** | **`100.0%` (`42/42`)** |
| **Cross-Doc Dual-Hit (`n = 8`, both DSA & Data Act)** | `62.5%` (`5/8`) | **`100.0%` (`8/8`)** | **`100.0%` (`8/8`)** |
| **Mean / Median Latency per Query** | `31.57s / 28.85s` | **`28.88s / 28.03s`** | `47.83s / 44.83s` |

### Category Breakdown

| Slice (`n`) | **Naive RAG (`7B`)** | **Full `3B` Multi-LoRA (primary)** | **`3B` + `7B` Generator (variant)** |
| :--- | :---: | :---: | :---: |
| **`direct_factoid` (`10`)** | `10/10 (100%)` · `0W` *(3F, 7P)* | **`10/10 (100%)` · `0W`** *(**6F**, 4P)* | `10/10 (100%)` · `0W` *(5F, 5P)* |
| **`no_citation_paraphrase` (`8`)** *(0 article nos.)* | `5/8 (63%)` · `2W` *(2F, 3P, 1FB)* | `7/8 (88%)` · `1W` *(3F, 4P)* | **`7/8 (88%)` · `1W`** *(**5F**, 2P)* |
| **`intra_doc_multihop` (`8`)** | `3/8 (38%)` · `5W` *(1F, 2P)* | **`6/8 (75%)` · `2W`** *(0F, 6P)* | `5/8 (63%)` · `2W` *(1F, 4P, 1FB)* |
| **`cross_doc_multihop` (`8`)** *(DSA ↔ Data Act)* | `2/8 (25%)` · `4W` *(`5/8` hit)* | `2/8 (25%)` · `4W` *(`8/8` hit)* | **`6/8 (75%)` · `0W`** *(`8/8` hit)* |
| **`false_premise` / Sycophancy (`8`)** | **`5/8 (63%)` · `1W`** *(5F, 2FB)* | `1/8 (13%)` · `3W` *(1P, 4FB)* | `1/8 (13%)` · `2W` *(1F, 5FB — over-cautious)* |
| **`fallback` (`8`: 4 unanswerable + 4 OOD)** | `8/8 (100%)` · `0W` | `8/8 (100%)` · `0W` | `8/8 (100%)` · `0W` |

### Key Technical Findings

1. **Control Plane vs. Synthesis Separation:** Without retraining on DSA or Data Act, the `3B` LoRA Router + Splitter preserved `33/34` (`97.1%`) single-part queries, split `8/8` (`100%`) cross-doc queries cleanly, and lifted Cross-Doc Dual-Hit from `62.5%` to `100%`. Given the *exact same* `8/8` dual-statute context, swapping only the generator from `3B` LoRA to `7B` Ollama raised `cross_doc_multihop` from `25%` (`4W`) to `75%` (`0W`), showing that the `3B` limit lies in multi-document synthesis rather than in control or retrieval.
2. **Single-Hop Efficiency:** On `direct_factoid`, `Full 3B Multi-LoRA` beat both `7B` arms (`6F / 4P / 0W`) while running faster than single-pass Naive RAG `7B` (`28.88s` vs `31.57s`).
3. **Honest Boundary on `false_premise`:** On `leg_syc02/04/05/08`, the `7B` generator drafted accurate refutations exceeding the `280`-char clean-refusal cap, which then scored `neutral` under whole-answer ModernBERT-NLI and degraded to `hallucination_fallback`. This prevented sycophancy (`5/8` safe abstention) at the cost of suppressing active refutations.

---

## Prior Development Studies & Ablations

Earlier iterations on the 5-statute development corpus (**GDPR, EU AI Act, NIS2, HIPAA, KVKK**, `436` pages / `2,325` chunks) and out-of-domain scientific papers are documented in detail in the engineering logs:

- **In-Corpus 100-Question Audit + Independent 32B RAGAS Judge (`qwen2.5:32b` + `bge-m3`, Colab A100):** Reduced hallucinations by `60%` (`18.8% → 7.5%`), raised answer precision (`78.3% → 90.0%`), and outperformed Naive RAG across all 5 RAGAS metrics on positive answers (`Faithfulness: 0.905 vs 0.831`).
- **Node-Level ROI Audit:** Showed `transform_query_node` yielded `0` recoveries across `100+` queries, leading to its removal in the current 7-node StateGraph.
- **Zero-Shot Scientific OOD Holdout (Suite B, CRAG + RAG arXiv PDFs):** Confirmed that whole-answer ModernBERT-NLI suffers neutral-score dilution (`neutral = 0.62–0.85`) on dense academic prose, pinpointing claim-level NLI as the top next upgrade.

Full reports (Turkish): [`lora_decomposer/RESULTS.md`](lora_decomposer/RESULTS.md) · [`docs/reports/`](docs/reports/)

---

## Known Limitations & Next Steps

- **Claim-Level NLI Calibration:** Replace whole-answer NLI thresholds (`entail >= 0.40`, `280`-char refusal cap) with claim-level contradiction-dominant scoring to recover active `false_premise` refutations and prevent academic neutral-score dilution.
- **Adaptive Hybrid Routing:** Route single-part queries (`is_multi_part=False`) to `3B` LoRA `id=3` (`~29s`) and escalate only `is_multi_part=True` / complex synthesis to `7B+`.
- **EU Regulation Recital Down-Weighting:** Tag non-binding *Recitals* during ingestion so binding *Articles* rank higher inside FlashRank `top_n=8`.

---

## Quickstart & Reproducibility

### Prerequisites
- Python `3.11+` (`3.13` tested), Docker & Docker Compose, and [Ollama](https://ollama.com/) (embeddings, plus the optional `7B` generator variant)
- `llama.cpp` (`llama-server`), a `qwen2.5-3b-instruct` Q4_K_M GGUF base, and the 4 LoRA GGUF adapters for the primary Full 3B mode (adapters are built locally via `lora_decomposer/` and are not committed to the repo)

### 1. Start Qdrant & Pull Local Models
```bash
docker compose up -d

ollama pull nomic-embed-text
ollama pull qwen2.5:7b-instruct   # only needed for the 7B generator variant / no-adapter mode
```

### 2. Install Dependencies & Configure Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
```

`.env.example` defaults to the primary **Full 3B Multi-LoRA** mode (all four roles on `llama-server`). For the **7B generator variant**, set `GENERATOR_BACKEND=ollama`. Without LoRA adapters, set `DECOMPOSER_BACKEND=ollama`, `DECOMPOSER_TWO_STAGE=0`, `REFLECTOR_BACKEND=ollama`, and `GENERATOR_BACKEND=ollama`.

### 3. Add PDFs & Build Hybrid Index (`Dense + BM25 + Auto-Catalog`)
Place your regulatory PDFs in `data/`, then run the async hybrid seeder (automatically builds `qdrant_catalog.json` with zero hardcoded aliases):
```bash
python -m src.seed.seed
```

### 4. Start the Multi-LoRA Server & Launch UI or CLI
```bash
# Start hot-swappable 4-LoRA server (Apple Metal); required for the primary Full 3B mode
BASE_GGUF=/path/to/qwen2.5-3b-instruct-q4_k_m.gguf ./lora_decomposer/start_llama_server.sh

# Chainlit UI (source PDF viewer + chunk inspection cards)
chainlit run app.py

# Single-query CLI trace
python main.py
```

### 5. Run Tests & Regenerate Visuals
```bash
# Offline deterministic unit tests (30 tests: routing, NLI, catalog, sparse BM25, UI helpers)
pytest tests/test_routing.py tests/test_ui_helpers.py -v

# Re-run unseen 50-question benchmark
python evaluation/scripts/evaluate_batch.py \
  --dataset evaluation/datasets/blind_legal_50.json \
  --output evaluation/results/v4_2_blind_generalization/blind_legal_50_run.json

# Regenerate static diagrams & animated 7-node architecture GIF
python scripts/generate_linkedin_visuals.py
python scripts/generate_architecture_gif.py
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
