#!/usr/bin/env bash
# Move the project between your Mac and NYU HPC Cloud Bursting. Run ON THE MAC from the MovementRAG folder.
# Cloud Bursting is reached only through Open OnDemand (https://ood.burst.hpc.nyu.edu/), so files travel
# as zip files through the Jupyter file browser: Upload going in, Download coming out.
#
#   ./hpc/sync.sh pack                       # → MovementRAG-upload.zip  (code, notes, chroma_db, questions)
#                                            #   upload it to your Jupyter home folder, then run the
#                                            #   "Unpack the upload" cell in hpc/MovementRAG.ipynb
#   ./hpc/sync.sh unpack <results.zip>       # after downloading movementrag-results.zip from Jupyter:
#                                            #   puts eval results, chat feedback and job logs back in place
#
# Never packed: .env (secrets, made on the cluster by the notebook), .venv, Obsidian/Claude settings,
# and your local eval results, feedback and logs.
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-}" in
  pack)
    out="MovementRAG-upload.zip"
    rm -f "$out"
    zip -rq "$out" . \
      -x '.venv/*' 'build/*' '.venv-vllm/*' '.obsidian/*' '.claude/*' '.git/*' '.env' '*.zip' \
         '*.DS_Store' '*__pycache__/*' '.gradio/*' \
         '_rag/eval/*' '_rag/feedback/*' 'hpc/logs/*' '*.bak' 'deploy/*'
    echo "Wrote $PWD/$out ($(du -h "$out" | cut -f1)). Upload it, plus hpc/MovementRAG.ipynb the first time, to your Jupyter home folder."
    ;;
  unpack)
    zipfile="${2:?usage: $0 unpack <path to movementrag-results.zip>}"
    # The zip holds _rag/eval/…, _rag/feedback/… and hpc/logs/… relative to the project folder.
    # -n: never overwrite a file you already have here.
    unzip -n "$zipfile" -d .
    echo "Done. Newest result folder: $(ls -td _rag/eval/*/ 2>/dev/null | head -1)"
    ;;
  *) echo "usage: $0 pack | unpack <results.zip>" >&2; exit 1 ;;
esac
