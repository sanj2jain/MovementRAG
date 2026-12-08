#!/usr/bin/env bash
# Serve an open-weights model with vLLM behind an OpenAI-compatible API.
# Runs on Linux with an NVIDIA GPU (not on macOS). Install once:  pip install -r requirements-vllm.txt
#
# What this does: vLLM downloads the model weights from Hugging Face (Qwen3 needs no account), loads
# them onto the GPU, and starts a web server at http://<host>:$PORT/v1 that speaks the same API as
# OpenAI. rag.py, app.py and evaluate.py talk to it exactly as they talk to Ollama on the Mac.
# vLLM's advantage is serving many requests at once (continuous batching), which is why it suits
# a public website and fast evaluation runs.
#
#   ./_rag/serve_vllm.sh                                   # Qwen/Qwen3-8B on :8000 (needs ~24 GB VRAM in bf16)
#   QUANT=fp8 ./_rag/serve_vllm.sh                         # ~12 GB VRAM (Ada/Hopper GPUs: L4, L40S, H100)
#   MODEL=Qwen/Qwen3-32B PORT=8001 QUANT=fp8 ./_rag/serve_vllm.sh   # a stronger judge for evaluate.py
#   TP=2 ./_rag/serve_vllm.sh                              # split across 2 GPUs
#
# Then point the app or the eval at it, without editing files:
#   LLM_BASE_URL=http://<host>:8000/v1 LLM_MODEL=Qwen/Qwen3-8B python3 _rag/app.py
#   JUDGE_BASE_URL=http://<host>:8001/v1 JUDGE_MODEL=Qwen/Qwen3-32B python3 _rag/evaluate.py
# or set the same values in [llm] / [judge] of _rag/rag_config.toml.
#
# If the server is reachable from the internet, set LLM_API_KEY: vLLM then requires it as a bearer
# token, and rag.py sends it automatically (api_key_env = "LLM_API_KEY").
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-8B}"
PORT="${PORT:-8000}"
MAX_LEN="${MAX_LEN:-16384}"          # prompt (~6 chunks × ~330 tokens + history) + answer fits easily
GPU_UTIL="${GPU_UTIL:-0.90}"
TP="${TP:-1}"

args=(serve "$MODEL"
      --host 0.0.0.0 --port "$PORT"
      --served-model-name "$MODEL"
      --max-model-len "$MAX_LEN"
      --gpu-memory-utilization "$GPU_UTIL"
      --tensor-parallel-size "$TP"
      --reasoning-parser qwen3          # Qwen3 <think> text goes to reasoning_content, not the answer
      --enable-prefix-caching)          # the system prompt is shared by every request

[[ -n "${QUANT:-}" ]] && args+=(--quantization "$QUANT")
[[ -n "${LLM_API_KEY:-}" ]] && args+=(--api-key "$LLM_API_KEY")

echo "vllm ${args[*]}" | sed 's/--api-key [^ ]*/--api-key ***/'
exec vllm "${args[@]}"
