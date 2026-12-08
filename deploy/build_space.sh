#!/usr/bin/env bash
# Stage the chat website for Hugging Face Spaces in build/space/, ready to upload.
# Run ON THE MAC from the MovementRAG folder, after build_chunks.py + load_chroma.py:
#
#   ./deploy/build_space.sh
#   hf upload <your-username>/<space-name> build/space . --repo-type space
#
# What goes in: the app (app.py, rag.py, rag_config.toml, app.css) and the prebuilt ChromaDB
# (~46 MB: note chunks + CultureTube videos), so the Space never rebuilds the index. What stays out:
# notes/, questions, eval results, feedback, .env and every secret. The model runs elsewhere: the Space
# calls an OpenAI-compatible API set through the Space's secrets (docs/DEPLOY.md).
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -d _rag/chroma_db ]] || { echo "No _rag/chroma_db: run build_chunks.py and load_chroma.py first." >&2; exit 1; }

OUT=build/space
rm -rf "$OUT"
mkdir -p "$OUT/_rag"
cp _rag/app.py _rag/rag.py _rag/rag_config.toml _rag/app.css "$OUT/_rag/"
cp -R _rag/chroma_db "$OUT/_rag/chroma_db"
mkdir -p "$OUT/_rag/feedback"
touch "$OUT/_rag/feedback/.gitkeep"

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

Settings (Space secrets): \`LLM_BASE_URL\`, \`LLM_MODEL\`, \`LLM_API_KEY\`; optional login with
\`APP_USERNAME\` and \`APP_PASSWORD\`.
EOF

echo "Staged $OUT ($(du -sh "$OUT" | cut -f1)), gradio $GRADIO. Next:"
echo "  hf upload <your-username>/<space-name> $OUT . --repo-type space"
