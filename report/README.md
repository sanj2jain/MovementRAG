# Final report

`main.pdf` is the final report (ACM `sigconf` layout, 7 pages + references + a one-page appendix). `main.tex` and `references.bib` are its source.

| File | Contents |
|---|---|
| `main.tex`, `references.bib` | Report source |
| `main.pdf` | Compiled report |
| `make_figures.py` | Builds `figures/*.pdf` and `data/derived.json` (every number in the results tables) from `data/` |
| `figures/` | Closed book vs RAG, retrieval ablations, closest-chunk distances |
| `data/20261208-*-job65426-*`, `data/20261208-*-job65375-*` | Copies of the two full HPC evaluation runs (the originals in `_rag/eval/` are git-ignored) |
| `data/retrieval_ablation.{json,md}` | Output of `_rag/ablate_retrieval.py` |

## Rebuild

```bash
cd ~/Documents/GitHub/MovementRAG
.venv/bin/python _rag/ablate_retrieval.py --out report/data   # ~1 min on CPU, no LLM needed
.venv/bin/python report/make_figures.py                       # needs matplotlib
cd report && tectonic -X compile main.tex                     # brew install tectonic; or upload to Overleaf
```
