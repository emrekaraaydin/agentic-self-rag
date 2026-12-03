#!/usr/bin/env bash
# Launch llama-server on Apple Metal with ONE shared qwen2.5:3b-instruct GGUF base
# and FOUR hot-swappable LoRA adapters:
#   id=0 -> crag_decomposer_router_3b_r16.gguf   (Adapter 1: Binary Router)
#   id=1 -> crag_decomposer_splitter_3b_r16.gguf (Adapter 2: Pure Extractive Splitter)
#   id=2 -> crag_reflector_3b_r16.gguf           (Adapter 3: Missing-Context Reflector)
#   id=3 -> crag_generator_3b_r16.gguf           (Adapter 4: Grounded RAG Generator)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BASE_GGUF="${BASE_GGUF:-<USER_HOME>/.ollama/models/blobs/sha256-5ee4f07cdb9beadbbb293e85803c569b01bd37ed059d2715faa7bb405f31caa6}"
ROUTER_LORA="${ROUTER_LORA:-${SCRIPT_DIR}/outputs_router/crag_decomposer_router_3b_r16.gguf}"
SPLITTER_LORA="${SPLITTER_LORA:-${SCRIPT_DIR}/outputs_splitter/crag_decomposer_splitter_3b_r16.gguf}"
REFLECTOR_LORA="${REFLECTOR_LORA:-${SCRIPT_DIR}/outputs_reflector/crag_reflector_3b_r16.gguf}"
GENERATOR_LORA="${GENERATOR_LORA:-${SCRIPT_DIR}/outputs_generator/crag_generator_3b_r16.gguf}"

LORA_ARG="${ROUTER_LORA},${SPLITTER_LORA},${REFLECTOR_LORA},${GENERATOR_LORA}"

HOST="${LLAMA_SERVER_HOST:-127.0.0.1}"
PORT="${LLAMA_SERVER_PORT:-8081}"
CTX_SIZE="${LLAMA_SERVER_CTX:-8192}"
PARALLEL_SLOTS="${LLAMA_SERVER_NP:-1}"

exec /opt/homebrew/bin/llama-server \
  -m "${BASE_GGUF}" \
  --lora "${LORA_ARG}" \
  --lora-init-without-apply \
  --host "${HOST}" \
  --port "${PORT}" \
  -c "${CTX_SIZE}" \
  -ngl 99 \
  -np "${PARALLEL_SLOTS}" \
  --alias qwen2.5-3b
