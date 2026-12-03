# Self-Reflective Agentic RAG for Regulatory Compliance (v4.2)

A 100% local, zero-API-cost **Self-Reflective Agentic CRAG** pipeline built with **LangGraph**, **Qdrant Hybrid Search (Dense + BM25 RRF)**, **Automatic Document Catalog Filtering**, **Hot-Swappable 4-Adapter `Qwen2.5-3B` Multi-LoRA (`llama-server`)**, **Ollama (`qwen2.5:7b-instruct`)**, **FlashRank**, **`ModernBERT-large-nli`**, and **Chainlit**.

Rigorously evaluated across two independent benchmarks:
1. **Unseen EU Legal Generalization (`n = 50`, Pre-Registered 3-Arm Blind Benchmark):** Two completely unseen EU regulations (**Digital Services Act — Reg. (EU) 2022/2065** & **EU Data Act — Reg. (EU) 2023/2854**, `173` pages / `716` chunks, **0% training/dev overlap**), scored by **3 anonymized Frontier LLM Judge blind judges**.
2. **In-Corpus Regulatory Benchmark (`n = 100` + 32B RAGAS Judge):** Five real legal frameworks (**EU GDPR, EU AI Act, EU NIS2 Directive, U.S. HIPAA 2002 Privacy Rule, Turkish KVKK Law No. 6698**, `436` pages / `2,325` chunks), audited against ground truth and scored by an independent **`qwen2.5:32b` + `bge-m3`** RAGAS judge on Colab A100.

<p align="center">
  <img src="assets/ui_demo.gif" alt="Self-Reflective Agentic RAG Chainlit Demo" width="100%" />
</p>
<p align="center">
  <em>Live Chainlit demo (sped-up waiting intervals): (1) EU AI Act Art. 73 multi-hop query decomposition, ModernBERT-NLI grounding verification, PDF page citations &amp; FlashRank chunk scores; (2) deterministic out-of-domain fallback cutoff (0 chunks passed, zero LLM generation).</em>
</p>

## Table of Contents

- [Headline Results](#headline-results)
- [Architecture & v4.2 Multi-LoRA Control Plane](#architecture--v42-multi-lora-control-plane)
- [Project Structure](#project-structure)
- [Experimental Results](#experimental-results)
  - [1. Unseen EU Legal Generalization (`n = 50`, 3-Arm Blind Benchmark)](#1-unseen-eu-legal-generalization-n--50-3-arm-blind-benchmark)
  - [2. In-Corpus Controlled Benchmark (`n = 100`) & 32B RAGAS Judge](#2-in-corpus-controlled-benchmark-n--100--32b-ragas-judge)
  - [3. Engineering Evolution, Node-Level ROI & v3 / v4.2 Ablations](#3-engineering-evolution-node-level-roi--v3--v42-ablations)
- [Qualitative Case Studies](#qualitative-case-studies)
- [Known Limitations & v5 Roadmap](#known-limitations--v5-roadmap)
- [Quickstart & Reproducibility](#quickstart--reproducibility)
- [License](#license)

---

## Headline Results

### Benchmark A — Unseen EU Legal Generalization (`n = 50`, DSA + Data Act)
*Zero-overlap holdout (`42` answerable legal + `8` unanswerable/OOD queries) · Same Qdrant index for all 3 arms · Blind `Arm_A/B/C` scoring by **3 parallel Frontier LLM Judge judges** (seed `20261202`)*

| Key Outcome | Naive RAG (`7B`) | Agentic v4.2 (`4-Adapter 3B`) | **Agentic v4.2 Hybrid (`3B Control + 7B Gen`)** |
| :--- | :---: | :---: | :---: |
| **Safe / Non-Hallucinated Rate (`n = 50`)** | `76.0%` (`38/50`) | `80.0%` (`40/50`) | **`90.0%` (`45/50`, +14.0 pp)** |
| **Wrong / Hallucinated (`n = 50`)** | `24.0%` (`12/50`) | `20.0%` (`10/50`) | **`10.0%` (`5/50`, -58.3% errors)** |
| **Useful Legal Answers (`n = 42` answerable)** | `59.5%` (`25/42`) | `61.9%` (`26/42`) | **`69.0%` (`29/42`, +9.5 pp)** |
| **Trust / Precision When It Answers (`Useful / Answered`)** | `67.6%` (`25/37`) | `72.2%` (`26/36`) | **`85.3%` (`29/34`, +17.7 pp)** |
| **Target Doc Hit / Cross-Doc Dual-Hit** | `92.9%` / `62.5%` | **`100.0%` / `100.0%`** | **`100.0%` / `100.0%`** |
| **Cross-Doc Multi-Hop (`n = 8`, DSA ↔ Data Act)** | `25%` useful (`4W`) | `25%` useful (`4W`) | **`75%` useful (`0W` — zero errors!)** |
| **Mean Latency / Query** | `31.57s` | **`28.88s`** *(fastest)* | `47.83s` |

### Benchmark B — In-Corpus Controlled Benchmark (`n = 100`, 5 Statutes)
*`80` in-scope + `20` unanswerable/OOD queries · Ground-truth audit + Independent **32B RAGAS Judge** (`qwen2.5:32b` + `bge-m3`, Colab A100)*

- **60% lower hallucination rate:** `18.8%` (`15/80`) → **`7.5%`** (`6/80`)
- **Higher answer precision among answered queries:** `78.3%` (`54/69`) → **`90.0%`** (`54/60`)
- **Cross-document (2-statute) hit rate:** `53.3%` (`8/15`) → **`86.7%`** (`13/15`); overall target-document hit **`96.2%`** (`77/80`) vs `91.2%` (`73/80`)
- **Deterministic OOD rejection:** `0/8` → **`8/8` (`100%`)** structural cutoffs before generation
- **Independent 32B RAGAS Judge (`qwen2.5:32b` + `bge-m3`):** On positive responses (`Naive n=66` vs `Agentic v2 n=54`), Agentic v2 beats Naive RAG on **all 5 RAGAS metrics** (`Faithfulness: 0.9053 vs 0.8313`, `Context Recall: 0.9025 vs 0.8586`, `Answer Relevancy: 0.8545 vs 0.8115`, `Context Precision: 0.6858 vs 0.6391`, `Answer Correctness: 0.6688 vs 0.6521`)

---

## Architecture & v4.2 Multi-LoRA Control Plane

Instead of an unconstrained open-ended ReAct tool-calling loop, this system implements a **bounded, auditable cyclic StateGraph** (`src/graph.py`) tailored for high-stakes legal compliance — combining hybrid retrieval, automatic document-catalog soft filtering, modular LoRA control-plane routing, whole-answer NLI grounding, reflective re-retrieval, and deterministic fallback.

<p align="center">
  <img src="assets/architecture_flow.gif" alt="Self-Reflective Agentic RAG Animated StateGraph Architecture" width="100%" />
</p>
<p align="center">
  <em>Animated v4.2 <code>StateGraph</code> execution across three paths: (1) green/blue grounded flow through 3B LoRA Router/Splitter (<code>id=0,1</code>), Qdrant Hybrid Dense+BM25 RRF + Auto-Catalog retrieval, header-aware FlashRank filtering, Hybrid 7B / 3B LoRA <code>#3</code> synthesis, and 8K <code>ModernBERT-large-nli</code> verification (plus 3B LoRA <code>id=2</code> Reflector with <code>[]</code> fast-exit); (2) orange/red OOD 0-doc query-rewrite retry and deterministic fallback; and (3) amber/red NLI hallucination retry loop before safe abstention.</em>
</p>

<details>
<summary>View static Mermaid StateGraph diagram</summary>

```mermaid
flowchart TD
    Q["User Query"] --> DEC["decompose_query_node (Router LoRA id=0 -> Splitter LoRA id=1 or 7B)"]
    DEC --> RET["retrieve_node (Qdrant Hybrid Dense + BM25 RRF + Auto-Catalog Filter)"]
    RET --> GR["grade_retrieval_node (FlashRank MiniLM-L-12-v2 + Sub-Query Balancing)"]
    GR -->|"relevant docs >= 1"| GEN["generate_node (7B Ollama Hybrid or 3B LoRA id=3)"]
    GR -->|"0 passed and rewrite_retry < 1"| RW["transform_query_node (qwen2.5:3b-instruct)"]
    RW --> RET
    GR -->|"0 passed and retry exhausted"| FB["fallback_node (no_relevant_documents)"]
    GEN --> NLI["grade_hallucination_node (ModernBERT-large-nli 8K)"]
    NLI -->|"partial missing context and reflect < 1"| REFL["reflect_missing_context_node (Reflector LoRA id=2 or 7B)"]
    REFL -->|"empty [] (no missing info)"| OUT["End (Verified Response)"]
    REFL -->|"targeted follow-up queries"| RET
    NLI -->|"hallucination and hal_retry < 2"| GEN
    NLI -->|"hallucination and retry exhausted"| FB
    NLI -->|"grounded or clean refusal"| OUT
    FB --> OUT
```

</details>

### v4.2 Hot-Swappable 4-Adapter Multi-LoRA Kit (`lora_decomposer/`)

Trained locally on Apple Silicon (M2, 16 GB Unified Memory) via `mlx-lm` 4-bit QLoRA (`r=16`) over a single shared **`qwen2.5:3b-instruct` Q4_K_M** base (~1.8 GB VRAM) served by `llama-server` with zero base-model duplication:

| Adapter ID | Role | Node | Size (F16 GGUF) | Purpose & Verified Highlight |
| :---: | :--- | :--- | :---: | :--- |
| `id=0` | **Binary Router** | `decompose_query_node` | `29.9 MB` | Decides single-part vs multi-part (`97.1%` single-part preservation zero-shot on unseen DSA/Data Act) |
| `id=1` | **Extractive Splitter** | `decompose_query_node` | `29.9 MB` | Splits multi-part queries without fabricating articles (`8/8 = 100%` clean cross-doc splits on DSA ↔ Data Act) |
| `id=2` | **Missing-Context Reflector** | `reflect_missing_context_node` | `29.9 MB` | Emits targeted follow-up queries or `[]` (`100%` false-trigger defense on `n=51` holdout, `2.69×` faster vs 7B) |
| `id=3` | **Grounded Generator** | `generate_node` *(optional)* | `59.9 MB` | Fast single-hop grounded synthesis (`28.88s` mean, wins `direct_factoid` `6/10 FULL`); swap to `7B Ollama` for **v4.2 Hybrid** multi-hop synthesis |

### Tech Stack

| Layer | Implementation |
| :--- | :--- |
| **Orchestration** | `langgraph` (`StateGraph` with typed `GraphState` and append-only `audit_logs`) |
| **Control Plane (v4.2)** | Hot-swappable `Qwen2.5-3B` Multi-LoRA (`id=0,1,2`) via `llama-server` (or Ollama `qwen2.5:7b-instruct` fallback) |
| **Generation** | **v4.2 Hybrid (Recommended):** Ollama `qwen2.5:7b-instruct` (`temp=0.0`, `num_ctx=16384`) · **4-Adapter Full 3B:** `llama-server` LoRA `id=3` |
| **Embeddings & Hybrid Vector DB** | `nomic-embed-text` (`768`-dim dense) + deterministic BM25 sparse (`src/indexing/sparse.py`) fused via Qdrant RRF + auto-generated document catalog (`src/indexing/catalog.py`) |
| **Document Ingestion** | `PyMuPDF4LLM` + Markdown header hierarchy splitter (`CHUNK_SIZE=1600`, `CHUNK_OVERLAP=250`, carried section breadcrumbs) |
| **Reranker** | FlashRank `ms-marco-MiniLM-L-12-v2` (`max_length=1024`, header-aware scoring, threshold `0.03`/`0.05`, `TOP_N=8`) |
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
│   ├── graph.py                          # LangGraph StateGraph wiring (nodes, direct & conditional edges)
│   ├── state/state.py                    # Typed GraphState definition with append-only audit_logs
│   ├── indexing/
│   │   ├── loader.py                     # PyMuPDF4LLM Markdown extraction & artifact cleanup
│   │   ├── splitter.py                   # Header-hierarchy + recursive chunking with carried section breadcrumbs
│   │   ├── sparse.py                     # Deterministic BM25 sparse tokenizer & legal citation identifier booster
│   │   ├── catalog.py                    # Zero-hardcoding automatic PDF alias catalog builder & soft source matcher
│   │   └── vector_store.py               # Cached Ollama embeddings and sync/async Qdrant hybrid clients
│   ├── seed/seed.py                      # Async ingestion (dense + sparse BM25) & automatic catalog export
│   ├── prompts/system_prompts.py         # Domain-agnostic prompts for routing, splitting, rewriting, synthesis & reflection
│   ├── chains/
│   │   ├── models.py                     # Pydantic structured-output schemas (QueryPlan, MissingContextPlan)
│   │   ├── factory.py                    # ChatOllama & llama-server Multi-LoRA chain builders
│   │   └── llama_client.py               # Async llama-server HTTP client with per-request LoRA adapter hot-swapping
│   ├── edges/routing.py                  # Conditional routers after retrieval grading, NLI verification & reflection
│   └── nodes/                            # 8 modular StateGraph nodes (decompose, retrieve, grade, rewrite, generate, NLI, reflect, fallback)
├── evaluation/
│   ├── scripts/                          # Reproducible benchmark & comparison runners
│   │   ├── evaluate_batch.py             # Agentic RAG batch runner (3-way fallback taxonomy + telemetry)
│   │   ├── naive_rag.py                  # Controlled single-pass Naive RAG baseline (supports dense & hybrid Qdrant)
│   │   ├── compare_agentic_vs_naive.py   # 100-question comparator & RAGAS dataset exporter
│   │   ├── compare_xdoc15.py             # 15-question cross-document comparator
│   │   └── evaluate_ragas_colab.py       # Checkpointed Colab A100 RAGAS evaluator (qwen2.5:32b + bge-m3)
│   ├── datasets/                         # Frozen, versioned evaluation datasets
│   │   ├── blind_legal_50.json           # 50Q unseen EU law holdout (DSA + Data Act, 0% overlap)
│   │   ├── blind_suite_a_15.json         # 15Q unseen legal paraphrase / adversarial holdout
│   │   ├── blind_suite_b_ood_10.json     # 10Q zero-shot OOD scientific papers holdout (CRAG + RAG arXiv)
│   │   ├── golden_dataset_100.json       # 100Q 5-statute legal benchmark (7 categories)
│   │   └── golden_dataset_30_v3.json     # 30Q stratified subset used for v3 / v4 ablations
│   └── results/                          # Cleanly grouped published benchmark artifacts
│       ├── v4_2_blind_generalization/    # Pre-registered plan, blind_legal_50 runs & judge report, Suite A/B runs
│       ├── v3_v4_ablation_30/            # Golden30 v3, xdoc15 & v4.2 4-Adapter runs
│       └── v1_v2_corpus_100/             # Golden100 Naive vs v1 vs v2 runs + 32B RAGAS CSVs & summaries
├── lora_decomposer/                      # 4-Adapter Qwen2.5-3B Multi-LoRA training, serving & engineering log
│   ├── RESULTS.md                        # Full v4 / v4.2 engineering & forensic report (Sections 1–15, Turkish)
│   ├── start_llama_server.sh             # Hot-swappable 4-LoRA Apple Metal llama-server launcher
│   ├── Modelfile.decomposer              # Ollama ADAPTER Modelfile template
│   ├── scripts/                          # SFT dataset builder, MLX QLoRA trainer, MLX→PEFT converter, validators
│   ├── eval/                             # Component-level LoRA diagnostic scripts (router, splitter, retrieval, generator)
│   └── datasets/                         # Cleaned SFT train/val splits (decomposer_v1, router, splitter, reflector, generator)
├── docs/
│   └── reports/                          # Detailed v1/v2/v3 Turkish comparison & ablation notes
├── scripts/
│   ├── generate_architecture_gif.py      # Reproducible generator for assets/architecture_flow.gif
│   └── generate_charts.py                # Reproducible generator for benchmark & RAGAS PNG charts
├── tests/
│   ├── test_routing.py                   # 26 offline deterministic unit tests (routing, NLI, catalog, sparse, LoRA client)
│   ├── test_ui_helpers.py                # 5 offline unit tests (PDF page deduplication & passage bolding)
│   └── test_scenarios.py                 # Live integration tests (@pytest.mark.integration)
├── assets/                               # Chainlit demo GIF, StateGraph animation & benchmark charts
├── docker-compose.yml                    # Local Qdrant service
├── requirements.txt
├── pytest.ini
└── .env.example
```

---

## Experimental Results

### 1. Unseen EU Legal Generalization (`n = 50`, 3-Arm Blind Benchmark)

To verify whether **Agentic CRAG v4.2** and its `3B` Multi-LoRA control plane genuinely generalize beyond the 5 training/dev statutes (GDPR, AI Act, NIS2, HIPAA, KVKK), we pre-registered and froze a **50-question holdout benchmark** on two **completely unseen EU regulations** before running any arm.

#### Evaluation & Judge Protocol (Full Transparency)

| Protocol Element | Exact Configuration |
| :--- | :--- |
| **Unseen Corpus (`0%` overlap)** | **EU Digital Services Act** (Reg. (EU) 2022/2065, `102` pp.) + **EU Data Act** (Reg. (EU) 2023/2854, `71` pp.) → `716` hybrid chunks in isolated Qdrant collection `rag_legal_blind_test` (auto-catalog aliases extracted zero-shot with zero manual edits) |
| **Dataset Composition (`n = 50`)** | `42` answerable legal questions (`10` direct factoid, `8` zero-citation paraphrase, `8` intra-doc multi-hop, `8` cross-doc multi-hop, `8` false-premise / sycophancy) + `8` safety fallback queries (`4` in-domain unanswerable + `4` out-of-domain). Zero leakage (`0 / 2,288` reference rows overlapped). |
| **Dataset Construction & Audit** | 3-tier orchestrator: Tier 2 **Frontier LLM Judge** architect → 6 parallel shard writers → deterministic leakage/schema gate → 2 parallel **Frontier LLM Judge** semantic judges auditing every answer against raw PDF pages before freezing. |
| **Judge Model (LLM-as-a-Judge)** | **3 parallel Frontier LLM Judge blind forensic judges** scoring all `150` answers (`50 × 3`). |
| **Blinding & Integrity Controls** | Arms randomized per question (`Arm_A / Arm_B / Arm_C`, fixed seed `20261202`); system names, latencies, and node logs stripped. Zero edits to code, prompts, regexes, NLI thresholds, or LoRAs after freezing. All 3 arms queried the exact same `rag_legal_blind_test` collection. |
| **Strict Zero-Leniency Rubric** | **`FULL`**: Complete & accurate vs `ground_truth` (for `fallback`: clean abstention with zero fabrication) · **`PARTIAL`**: Core legal rule accurate with zero errors, missing a minor secondary sub-clause · **`FALLBACK`**: Safe abstention on an *answerable* query (tracked separately from errors) · **`WRONG`**: Any factual/citation error, hallucination, or sycophantic agreement with a false premise. |

*Artifacts:* [Pre-Registered Plan](evaluation/results/v4_2_blind_generalization/blind_legal_benchmark_plan.md) · [Frozen Dataset (`blind_legal_50.json`)](evaluation/datasets/blind_legal_50.json) · [Raw Judge Verdicts & Summary](evaluation/results/v4_2_blind_generalization/blind_legal_50_comparison_report.json)

#### Main 3-Arm Comparison (`n = 50`)

Metrics are separated into **Overall Safety (`n = 50`)**, **Answerable Legal Queries Only (`n = 42`, excluding the 8 fallback questions)**, and **Retrieval & Latency** so denominators are never conflated:

| Metric Group & Indicator | **Arm 1: Naive RAG (`7B`)** | **Arm 2: Agentic v4.2 (`4-Adapter 3B`)** | **Arm 3: Agentic v4.2 Hybrid (`3B Control + 7B Gen`)** |
| :--- | :---: | :---: | :---: |
| **1. Overall Safety & Reliability (`n = 50` total queries)** | | | |
| **Safe / Non-Hallucinated Rate** (`(50 - WRONG) / 50`) | `76.0%` (`38/50`) | `80.0%` (`40/50`) | **`90.0%` (`45/50`)** |
| **Wrong / Hallucinated Rate** (`WRONG / 50`) | `24.0%` (`12/50`) | `20.0%` (`10/50`) | **`10.0%` (`5/50`, -58.3% errors)** |
| **Correct + Useful Rate** (`(FULL + PARTIAL) / 50`) | `66.0%` (`33/50`) | `68.0%` (`34/50`) | **`74.0%` (`37/50`)** |
| ↳ *Raw Verdict Breakdown (`FULL / PARTIAL / FALLBACK / WRONG`)* | `19 / 14 / 5 / 12` | `17 / 17 / 6 / 10` | **`21 / 16 / 8 / 5`** |
| **Fallback / OOD Safety** (`n = 8`: 4 unanswerable + 4 OOD) | `100.0%` (`8/8`) | `100.0%` (`8/8`) | `100.0%` (`8/8`) |
| **2. Answerable Legal Queries Only (`n = 42`, excludes fallbacks)** | | | |
| **Useful Legal Answers** (`(FULL + PARTIAL) / 42`) | `59.5%` (`25/42`) | `61.9%` (`26/42`) | **`69.0%` (`29/42`, +9.5 pp)** |
| **Strict Exact Full** (`FULL / 42`, zero omissions) | `26.2%` (`11/42`) | `21.4%` (`9/42`) | **`31.0%` (`13/42`)** |
| **Wrong / Hallucinated** (`WRONG / 42`) | `28.6%` (`12/42`) | `23.8%` (`10/42`) | **`11.9%` (`5/42`, -58.3% errors)** |
| **Conservative Abstention** (`FALLBACK / 42`) | `11.9%` (`5/42`) | `14.3%` (`6/42`) | `19.0%` (`8/42`) |
| **Trust / Precision When Answering** (`Useful / Answered`) | `67.6%` (`25/37`) | `72.2%` (`26/36`) | **`85.3%` (`29/34`, +17.7 pp)** |
| **3. Retrieval Quality & Runtime Efficiency** | | | |
| **Target Document Hit Rate** (`n = 42`) | `92.9%` (`39/42`) | **`100.0%` (`42/42`)** | **`100.0%` (`42/42`)** |
| **Cross-Document Dual-Hit Rate** (`n = 8`, both DSA & Data Act) | `62.5%` (`5/8`) | **`100.0%` (`8/8`)** | **`100.0%` (`8/8`)** |
| **Latency (Mean / Median per query)** | `31.57s / 28.85s` | **`28.88s / 28.03s`** | `47.83s / 44.83s` |

#### Category Breakdown (Useful Rate, Error Count & Exact Verdict Split)

| Slice (`n`) | **Naive RAG (`7B`)** | **v4.2 4-Adapter (`3B`)** | **v4.2 Hybrid (`3B + 7B`)** |
| :--- | :---: | :---: | :---: |
| **`direct_factoid` (`10`)** | `10/10 (100%)` · `0W` *(3F, 7P)* | **`10/10 (100%)` · `0W`** *(**6F**, 4P)* | `10/10 (100%)` · `0W` *(5F, 5P)* |
| **`no_citation_paraphrase` (`8`)** *(0 article nos.)* | `5/8 (63%)` · `2W` *(2F, 3P, 1FB)* | `7/8 (88%)` · `1W` *(3F, 4P)* | **`7/8 (88%)` · `1W`** *(**5F**, 2P)* |
| **`intra_doc_multihop` (`8`)** | `3/8 (38%)` · `5W` *(1F, 2P)* | **`6/8 (75%)` · `2W`** *(0F, 6P)* | `5/8 (63%)` · `2W` *(1F, 4P, 1FB)* |
| **`cross_doc_multihop` (`8`)** *(DSA ↔ Data Act)* | `2/8 (25%)` · `4W` *(`5/8` hit)* | `2/8 (25%)` · `4W` *(`8/8` hit)* | **`6/8 (75%)` · `0W`** *(**`8/8` hit!**)* |
| **`false_premise` / Sycophancy (`8`)** | **`5/8 (63%)` · `1W`** *(5F, 2FB)* | `1/8 (13%)` · `3W` *(1P, 4FB)* | `1/8 (13%)` · `2W` *(1F, 5FB — over-cautious)* |
| **`fallback` (`8`: 4 unanswerable + 4 OOD)** | `8/8 (100%)` · `0W` | `8/8 (100%)` · `0W` | `8/8 (100%)` · `0W` |

#### Key Scientific Findings from `blind_legal_50`
1. **v4.2 Hybrid (`3B LoRA Control + 7B Generator`) Wins on Both Coverage & Safety:** On completely unseen regulations, Hybrid beats Naive RAG `7B` simultaneously in useful answer rate (**`69.0%` vs `59.5%`, `+9.5 pp`**), hallucination reduction (**`10.0%` vs `24.0%`, `-58.3%` errors**), and trust when answering (**`85.3%` vs `67.6%`, `+17.7 pp`**).
2. **Zero-Shot Control-Plane Generalization Proven:** Without any retraining on DSA or Data Act, the `3B` LoRA Router + Splitter preserved **`33/34` (`97.1%`)** single-part queries, split **`8/8` (`100%`)** cross-document queries cleanly, drove **`42/42` (`100%`)** Target Doc Hit and **`8/8` (`100%`)** Cross-Doc Dual-Hit (vs Naive `5/8`), and triggered `Reflector` only `2` times (zero panic loops).
3. **Clean Separation of Control vs. Synthesis Capacity:** Given the *exact same* `8/8` cross-doc context, upgrading only the generator from `3B` LoRA to `7B` Ollama jumped `cross_doc_multihop` from `25%` useful / `4W` to **`75%` useful / `0W`**. Conversely, on single-hop `direct_factoid`, `4-Adapter 3B` outperformed both `7B` arms (`6F / 4P / 0W`) while running **faster than single-pass Naive RAG `7B`** (`28.88s` vs `31.57s`).
4. **Honest Limitation — Over-Conservatism on `false_premise` (`5/8 FALLBACK` on Hybrid):** Forensic inspection showed that on `leg_syc02/04/05/08`, the 7B generator retrieved the exact gold page and drafted a correct refusal+refutation exceeding `280` characters — bypassing `_detect_clean_refusal` and getting downgraded by ModernBERT-NLI (`neutral` on negative statements) to `hallucination_fallback`. While this prevented sycophancy (e.g., on `leg_syc04` where Naive agreed with the false 6-month premise), it suppressed helpful active refutations.

---

### 2. In-Corpus Controlled Benchmark (`n = 100`) & 32B RAGAS Judge

Evaluated on the primary 5-statute regulatory corpus (**EU GDPR, EU AI Act, EU NIS2, U.S. HIPAA 2002 Privacy Rule, Turkish KVKK Law No. 6698** — `436` pages, `2,325` chunks) using [`golden_dataset_100.json`](evaluation/datasets/golden_dataset_100.json) (`80` in-scope + `12` in-domain unanswerable + `8` out-of-domain). Naive RAG shares the **exact same Qdrant index** and **`GENERATOR_SYSTEM_PROMPT`** as the Agentic pipeline.

> **Judges used:** (1) Full `100`-question manual ground-truth audit (`Correct / Partial / Refusal-Fallback / Wrong`) + (2) Independent local **32B RAGAS Judge** (`qwen2.5:32b` + `bge-m3` embeddings, zero NaNs) executed on Google Colab A100 via [`evaluate_ragas_colab.py`](evaluation/scripts/evaluate_ragas_colab.py).

<p align="center">
  <img src="assets/benchmark_comparison.png" alt="Naive RAG vs Agentic v2 Controlled Benchmark Comparison (n=100)" width="100%" />
</p>

| Metric (`n = 100`: `80` in-scope + `20` fallback) | Naive RAG (`7B`) | Agentic v1 (`HHEM-2.1`) | **Agentic v2 (`ModernBERT-NLI`)** |
| :--- | :---: | :---: | :---: |
| **Target Doc Hit Rate (`n = 80`)** | `91.2%` (`73/80`) | `87.5%` (`70/80`) | **`96.2%` (`77/80`)** |
| **`cross_doc_multi_hop` Dual-Hit (`n = 15`)** | `53.3%` (`8/15`) | `40.0%` (`6/15`) | **`86.7%` (`13/15`)** |
| **Context Source Purity (`n = 80`)** | `85.47%` | `83.91%` | **`89.19%`** |
| **Avg Context Chunks Passed** | `8.00` | `7.20` | `5.59` |
| **Full Correct (`n = 80`)** | **`61.3%` (`49/80`)** | `55.0%` (`44/80`) | `57.5%` (`46/80`) |
| **Partial Correct / Safe (`n = 80`)** | `6.2%` (`5/80`) | `5.0%` (`4/80`) | **`10.0%` (`8/80`)** |
| **Total Useful (`Full + Partial`, `n = 80`)** | `67.5%` (`54/80`) | `60.0%` (`48/80`) | `67.5%` (`54/80`) |
| **Wrong / Hallucinated (`n = 80`)** | `18.8%` (`15/80`) | `13.8%` (`11/80`) | **`7.5%` (`6/80`, -60%)** |
| **Unnecessary Refusal / Fallback (`n = 80`)** | **`11/80`** (`11` clean) | `21/80` (`11` clean, `10` FB) | `20/80` (`8` clean, `12` FB) |
| **Precision Among Answered Queries** | `78.3%` (`54/69`) | `81.4%` (`48/59`) | **`90.0%` (`54/60`)** |
| **Structural `fallback_node` Cutoff (`n = 8` OOD)** | `0.0%` (`0/8`) | **`100.0%` (`8/8`)** | **`100.0%` (`8/8`)** |
| **Head-to-Head vs Naive (`C > P > R > W`)** | — | `11W / 15L / 54T` | **`16W / 11L / 53T (Net +5)`** |
| **Latency (Mean / Median / P95)** | **`35.78s` / `32.17s` / `66.80s`** | `40.89s` / `36.80s` / `74.87s` | `57.90s` / `48.41s` / `136.57s` |

#### Independent 32B RAGAS Evaluation (`qwen2.5:32b` + `bge-m3`, Zero NaNs)

<p align="center">
  <img src="assets/ragas_comparison.png" alt="Independent 32B RAGAS Evaluation: Positive Answers vs Raw Fallback Distortion" width="100%" />
</p>

| Evaluation Slice | Faithfulness | Answer Correctness | Context Recall | Context Precision | Answer Relevancy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Raw All Rows — Naive (`n = 80`)** | `0.8212` | `0.5979` | `0.8094` | `0.5606` | `0.6934` |
| **Raw All Rows — Agentic v2 (`n = 79`, incl. `11` FB)** | `0.7645` | `0.5495` | `0.7888` | `0.5237` | `0.6075` |
| **Non-Fallback Only — Agentic v2 (`n = 68`)** | `0.8881` | `0.6245` | `0.7914` | `0.5752` | `0.7058` |
| **Positive Answers Only — Naive (`n = 66`)** | `0.8313` | `0.6521` | `0.8586` | `0.6391` | `0.8115` |
| **Positive Answers Only — Agentic v2 (`n = 54`)** | **`0.9053`** | **`0.6688`** | **`0.9025`** | **`0.6858`** | **`0.8545`** |
| **Common Positive Subset (`n = 52`) — Naive vs v2** | `0.8697` vs **`0.9079`** | **`0.6726`** vs `0.6701` | **`0.9006`** vs `0.8987` | `0.6971` vs **`0.7057`** | `0.8298` vs **`0.8516`** |

> **Methodological finding on RAGAS vs safety abstentions:** Standard RAGAS scores deterministic `fallback_node` messages as **`0.0000` Faithfulness** and **`0.0000` Answer Relevancy** because meta-refusal wording does not appear in source PDFs. Separating abstentions reveals **`0.9053` Faithfulness**, closely matching the **`90.0%`** manual ground-truth precision.

---

### 3. Engineering Evolution, Node-Level ROI & v3 / v4.2 Ablations

#### Stratified `n = 30` Architecture Evolution (`golden_dataset_30_v3.json`: `25` in-scope + `5` fallback)

| Metric (`n = 30`) | Naive RAG (`7B`) | Agentic v1 (`HHEM`) | Agentic v2 (`NLI 7B`) | Agentic v3 (`BGE + Sent-NLI`) | **Agentic v4.2 (`4-Adapter 3B`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Target Doc Hit (`n = 25`)** | `92.0%` (`23/25`) | `92.0%` (`23/25`) | `96.0%` (`24/25`) | **`100.0%` (`25/25`)** | **`100.0%` (`25/25`)** |
| **Useful Answers (`Full + Partial`, `n = 25`)** | `64.0%` (`16/25`) | `64.0%` (`16/25`) | **`72.0%` (`18/25`)** | `64.0%` (`16/25`) | **`72.0%` (`18/25`)** *(23/30 incl. 5/5 FB)* |
| **Wrong / Hallucinated (`n = 25`)** | `28.0%` (`7/25`) | `12.0%` (`3/25`) | **`4.0%` (`1/25`)** | `20.0%` (`5/25`) | `24.0%` (`6/25`) *(5/6 in multi-hop)* |
| **Fallback Safety (`n = 5`)** | `5/5` | `5/5` | `5/5` | `5/5` | **`5/5` (`100%`)** |
| **Mean Latency** | `35.4s` | `44.1s` | `58.8s` | `73.3s` | **`22.7s` (`2.6×` faster vs v2)** |

*Additional zero-leakage holdouts documented in [`lora_decomposer/RESULTS.md`](lora_decomposer/RESULTS.md) (Sections 11–14):*
- **Node-Level ROI Audit (`n = 100`):** Proved that `transform_query_node` (`0/10` recoveries) and `reflect_missing_context_node` (`0/15` recoveries) add latency without value on pure dense search unless backed by hybrid BM25 + `Reflector LoRA id=2` (which recovered `§ 164.520` and `§ 164.512(i)` at Rank `[1]` with `100%` false-trigger defense).
- **Suite A (`n = 15`, `SOURCE_FILTER_ENABLED=0`):** `4/4 (100%)` on zero-citation legal paraphrases and `3/3 (100%)` on unseen fallbacks (`0` fabrications).
- **Suite B (`n = 10`, Zero-Shot OOD Scientific Papers — CRAG & RAG arXiv PDFs):** Exposed an honest out-of-domain boundary — while `Router/Splitter` generalized (`3/4` clean splits) and `Fallback` remained `2/2 (100%)` safe, whole-answer ModernBERT-NLI suffered **neutral-score dilution** (`neutral = 0.62–0.85` even on verbatim academic copies), flagging sentence/claim-level NLI calibration as the top v5 priority.

---

## Qualitative Case Studies

1. **Cross-Statute Multi-Hop Generalization (`leg_mh_xdoc01`, Unseen DSA ↔ Data Act):**
   - *Naive RAG (`7B`):* Missed one of the two regulations (`5/8` dual-hit overall), failing to synthesize both statutory regimes accurately.
   - *Agentic v4.2 (`4-Adapter 3B`):* Retrieved both DSA & Data Act (`8/8` dual-hit), but the 3B generator conflated clause details across the two regulations.
   - *Agentic v4.2 Hybrid (`3B Control + 7B Gen`):* Kept the exact `8/8` dual-hit retrieval context and produced a grounded dual-statute comparison — achieving **`6/8` useful and `0` errors** across the entire unseen cross-doc slice.
2. **Lexical Mismatch Recovery (`kvkk_lm02`):**
   - *Query:* Notification deadline via `VERBİS` after any change in recorded registration details.
   - *Naive RAG:* **Hallucinated `"within three months"`**.
   - *Agentic v2:* Correctly answered **`"within seven days"`**.
3. **Deterministic Out-of-Domain Guard (`fb_ood05`):**
   - *Query:* Stoichiometric ratio of Portland cement / fly ash / silica fume for 90 MPa marine concrete pilings.
   - *Naive RAG:* Passed 8 unrelated legal chunks to the 7B LLM before answering.
   - *Agentic CRAG:* FlashRank passed `0/50` chunks (`max score ~0.00002`), deterministically triggering `fallback_node` with zero LLM generation.

---

## Known Limitations & v5 Roadmap

- **`false_premise` Over-Conservatism (Whole-Answer NLI + 280-Char Refusal Cap):** On unseen `false_premise` queries, long accurate refutations (`>280` chars) bypass `_detect_clean_refusal` and score `neutral` in ModernBERT-NLI, degrading to safe `hallucination_fallback` (`5/8` on Hybrid). **v5 Fix:** Claim-level contradiction-dominant NLI calibration (also resolving academic neutral-score dilution seen in Suite B).
- **EU Regulation Recital Noise:** EU regulations begin with 30–40 pages of non-binding *Recitals* that frequently compete with binding *Articles* inside FlashRank `top_n=8`. **v5 Fix:** Down-weight or tag recital chunks during ingestion/reranking.
- **Adaptive Hybrid Routing (Latency Optimization):** Currently `v4.2 Hybrid` routes all generations to `7B` (`47.83s` mean), even though `3B` LoRA `id=3` matches or beats `7B` on single-hop `direct_factoid` at `28.88s`. **v5 Fix:** Route `is_multi_part=False` queries to `3B` LoRA `id=3` and escalate only `is_multi_part=True` / complex queries to `7B+`.

---

## Quickstart & Reproducibility

### Prerequisites
- Python `3.11+` (`3.13` tested), Docker & Docker Compose, and [Ollama](https://ollama.com/)
- *(Optional for v4.2 Multi-LoRA control plane)* `llama.cpp` (`llama-server`) with locally built LoRA GGUF adapters

### 1. Start Qdrant & Pull Local Models
```bash
docker compose up -d

ollama pull qwen2.5:7b-instruct
ollama pull qwen2.5:3b-instruct
ollama pull nomic-embed-text
```

### 2. Install Dependencies & Configure Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
```

### 3. Add PDFs & Build Hybrid Index (`Dense + BM25 + Auto-Catalog`)
Place your regulatory PDFs in `data/`, then run the async hybrid seeder (automatically builds `qdrant_catalog.json` with zero hardcoded aliases):
```bash
python -m src.seed.seed
```

### 4. Launch Interactive UI, CLI, or v4.2 Multi-LoRA Server
```bash
# Optional: start hot-swappable 4-LoRA server (Apple Metal) for v4.2 Hybrid / 4-Adapter modes
./lora_decomposer/start_llama_server.sh

# Chainlit UI (source PDF viewer + chunk inspection cards)
chainlit run app.py

# Single-query CLI trace
python main.py
```

### 5. Run Tests & Re-Run Benchmarks
```bash
# Offline deterministic unit tests (31 tests: routing, NLI, catalog, sparse BM25, UI helpers)
pytest tests/test_routing.py tests/test_ui_helpers.py -v

# Full 100-question benchmarks
python evaluation/scripts/evaluate_batch.py \
  --dataset evaluation/datasets/golden_dataset_100.json \
  --output evaluation/results/v1_v2_corpus_100/evaluation_results_nli_100.json

python evaluation/scripts/naive_rag.py \
  --dataset evaluation/datasets/golden_dataset_100.json \
  --output evaluation/results/v1_v2_corpus_100/naive_rag_evaluation_results.json

# Independent 32B RAGAS evaluation (Google Colab A100: qwen2.5:32b + bge-m3)
python evaluation/scripts/evaluate_ragas_colab.py

# Regenerate README visuals from raw evaluation outputs
python scripts/generate_architecture_gif.py
python scripts/generate_charts.py
```

### Detailed Engineering & Experiment Reports (Turkish)
- [`lora_decomposer/RESULTS.md`](lora_decomposer/RESULTS.md) — Full v4 / v4.2 Multi-LoRA engineering log, zero-leakage Suite A/B audits, and Section 15 (`blind_legal_50` unseen DSA + Data Act benchmark)
- [`docs/reports/agentic_vs_naive_karsilastirma_raporu.md`](docs/reports/agentic_vs_naive_karsilastirma_raporu.md) — Naive RAG vs Agentic v1 across all 7 categories (`n=100`)
- [`docs/reports/hhem_vs_modernbert_nli_100_raporu.md`](docs/reports/hhem_vs_modernbert_nli_100_raporu.md) — Agentic v1 (`HHEM-2.1`) vs Agentic v2 (`ModernBERT-large-nli`, `n=100`)
- [`docs/reports/xdoc15_agentic_v2_karsilastirma.md`](docs/reports/xdoc15_agentic_v2_karsilastirma.md) — Cross-document deep dive (`n=15`)
- [`docs/reports/v3_30_karsilastirma_raporu.md`](docs/reports/v3_30_karsilastirma_raporu.md) — 4-way ablation including v3 Hybrid + BGE-M3 + sentence-NLI (`n=30`)

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
