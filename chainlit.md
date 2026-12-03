# Self-Reflective Agentic RAG

This interface queries the local **Self-Reflective Agentic RAG** pipeline across your indexed legal and regulatory compliance PDFs:

- **EU GDPR (`CELEX_32016R0679_EN_TXT.pdf`)**: General Data Protection Regulation
- **EU AI Act (`OJ_L_202401689_EN_TXT.pdf`)**: Regulation (EU) 2024/1689 on Artificial Intelligence
- **EU NIS2 Directive (`CELEX_32022L2555_EN_TXT.pdf`)**: Network and Information Security Directive
- **U.S. HIPAA (`privrulepd.pdf`)**: 2002 HIPAA Privacy Rule Final Rule
- **Turkey KVKK (`kvkk_law_6698_en.pdf.pdf`)**: Law No. 6698 on the Protection of Personal Data (English translation)

### Architecture Highlights
- **Query Planning & Reflection:** Hot-swappable `Qwen2.5-3B` Multi-LoRA control plane (`Router #0`, `Splitter #1`, `Reflector #2`) on `llama-server` (with Ollama fallback) inside a bounded 7-node LangGraph `StateGraph`.
- **Hybrid Retrieval & Reranking:** Qdrant Hybrid Search (`nomic-embed-text` dense + deterministic BM25 sparse RRF), automatic zero-hardcoding document catalog filtering, and **FlashRank** balanced sub-query reranking (`0.03` floor, Top-8 chunks).
- **Hallucination Verification:** Whole-answer **ModernBERT-large-nli** (`8K` sliding window, `entailment >= 0.40`, `contradiction < 0.25`) with bounded retry caps and deterministic zero-LLM fallback on out-of-domain queries.
- **Verifiable Sources:** Click inline `[1]`, `[2]` links to open the exact PDF page in the side panel, or click **Show Retrieved Chunks** to inspect chunk text with matched passages highlighted in bold.
