#!/usr/bin/env bash
# Run the website (chat + read-only dashboard tabs) on this Mac with a temporary public link
# (https://<random>.gradio.live).
# The link works only while this script runs and the Mac stays awake, and changes on every start
# (and expires after a week). Run from anywhere:
#
#   ./deploy/share.sh
#
# The model is Qwen3-8B in Ollama on this Mac, the same model as the evaluation, at no cost.
# It uses [llm] in _rag/rag_config.toml; LLM_BASE_URL / LLM_MODEL / LLM_API_KEY override it, e.g. a
# hosted API: LLM_BASE_URL=https://router.huggingface.co/v1 LLM_MODEL=Qwen/Qwen3-30B-A3B ./deploy/share.sh
#
# Recommended in .env: APP_USERNAME and APP_PASSWORD. Without them anyone with the link can use the chat
# and read the dashboard, including the test questions and their reference answers. Chat only:
#   ./deploy/share.sh --chat-only
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -x .venv/bin/python ]] || { echo "No .venv: see Quick start in README.md." >&2; exit 1; }
[[ -d _rag/chroma_db ]] || { echo "No _rag/chroma_db: run build_chunks.py and load_chroma.py first." >&2; exit 1; }

envval() { [[ -n "${!1:-}" ]] && return 0; [[ -f .env ]] && grep -Eq "^$1=.+" .env; }
if ! { envval APP_USERNAME && envval APP_PASSWORD; }; then
  echo "Warning: no APP_USERNAME/APP_PASSWORD in .env, so anyone with the link can use the chat and read the dashboard." >&2
fi

if [[ -z "${LLM_BASE_URL:-}" ]]; then                       # default: Ollama on this Mac
  if ! curl -sf http://127.0.0.1:11434/api/version >/dev/null; then
    echo "Ollama isn't running: open the Ollama app (or run 'ollama serve') and try again." >&2; exit 1
  fi
  grep -q '^qwen3:8b' <<<"$(ollama list)" || { echo "Model missing: run 'ollama pull qwen3:8b'." >&2; exit 1; }
  # Keep the model loaded between questions, so a visitor after a quiet spell doesn't wait for it.
  curl -s http://127.0.0.1:11434/api/generate -d '{"model":"qwen3:8b","keep_alive":-1}' >/dev/null
fi

echo "Wait for the 'public URL' line below. Ctrl-C stops the site."
exec .venv/bin/python _rag/app.py --share "$@"
