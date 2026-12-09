#!/usr/bin/env bash
# Stage the website (chat + read-only dashboard) for Hugging Face Spaces in build/space/, ready to upload.
# Run ON THE MAC from the MovementRAG folder, after build_chunks.py + load_chroma.py:
#
#   ./deploy/build_space.sh
#   hf upload <your-username>/<space-name> build/space . --repo-type space
#
# What goes in: the app (app.py, rag.py, rag_config.toml, app.css), the prebuilt ChromaDB (~46 MB: note
# chunks + CultureTube videos), so the Space never rebuilds the index, and what the dashboard tabs read:
# dashboard*.py/css, evaluate.py, chunks.jsonl, the approved test questions and the saved runs in eval/.
# What stays out: notes/, feedback, .env and every secret. The model runs elsewhere: the Space calls an
# OpenAI-compatible API set through the Space's secrets (docs/DEPLOY.md).
#
# The test questions (with reference answers) and eval results are readable by anyone who can open the
# Space: make the Space private, or build with --chat-only to leave the dashboard and that data out.
set -euo pipefail
cd "$(dirname "$0")/.."
CHAT_ONLY=0
[[ "${1:-}" == "--chat-only" ]] && CHAT_ONLY=1
[[ -d _rag/chroma_db ]] || { echo "No _rag/chroma_db: run build_chunks.py and load_chroma.py first." >&2; exit 1; }

OUT=build/space
rm -rf "$OUT"
mkdir -p "$OUT/_rag"
cp _rag/app.py _rag/rag.py _rag/rag_config.toml _rag/app.css "$OUT/_rag/"
cp -R _rag/chroma_db "$OUT/_rag/chroma_db"
mkdir -p "$OUT/_rag/feedback"
touch "$OUT/_rag/feedback/.gitkeep"
if [[ $CHAT_ONLY == 0 ]]; then                   # without dashboard.py, app.py shows only the chat
  cp -p _rag/dashboard.py _rag/dashboard_viz.py _rag/dashboard.css _rag/evaluate.py _rag/chunks.jsonl "$OUT/_rag/"
  mkdir -p "$OUT/_rag/questions"
  cp _rag/questions/seed_questions.jsonl "$OUT/_rag/questions/"
  [[ -d _rag/eval ]] && cp -R _rag/eval "$OUT/_rag/eval"
fi

# Pin what built the database: ChromaDB's on-disk format must match the version that reads it.
ver() { .venv/bin/python -c "import importlib.metadata as m; print(m.version('$1'))"; }
GRADIO=$(ver gradio)
cat > "$OUT/requirements.txt" <<EOF
# CPU-only PyTorch for the embedding model (the default wheel bundles ~2 GB of unused CUDA libraries)
--extra-index-url https://download.pytorch.org/whl/cpu
torch
chromadb==$(ver chromadb)
sentence-transformers==$(ver sentence-transformers)
openai==$(ver openai)
EOF

# The YAML header tells Spaces how to run the app. Gradio itself comes from sdk_version.
cat > "$OUT/README.md" <<EOF
---
title: DanceRAG
emoji: 💃
colorFrom: gray
colorTo: indigo
sdk: gradio
sdk_version: $GRADIO
python_version: "3.12"
app_file: _rag/app.py
pinned: false
short_description: Cited answers about dance from curated notes
---

# DanceRAG

A retrieval-augmented chat assistant for dance knowledge. It answers from a curated corpus of dance
notes, cites its sources, says so when the notes don't cover a question, and recommends videos from
[CultureTube](https://culturetube.netlify.app/). Model: Qwen3-8B through an OpenAI-compatible API.
The tabs after the chat are the project dashboard (read-only here): the index, retrieval methods
compared on the test set, a question traced through the pipeline, and the saved evaluation runs.

Settings (Space secrets): \`LLM_BASE_URL\`, \`LLM_MODEL\`, \`LLM_API_KEY\`; optional login with
\`APP_USERNAME\` and \`APP_PASSWORD\`; optional \`JUDGE_BASE_URL\` and \`JUDGE_MODEL\` for the
groundedness check in the Evidence trace tab.
EOF

echo "Staged $OUT ($(du -sh "$OUT" | cut -f1)), gradio $GRADIO. Next:"
echo "  hf upload <your-username>/<space-name> $OUT . --repo-type space"
