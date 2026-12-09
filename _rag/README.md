# `_rag/`: retrieval, chat and evaluation

Everything that turns `notes/` into a chat assistant. All settings are in `rag_config.toml`.

| File | Purpose |
|---|---|
| `rag_config.toml` | Topics, chunk sizes, embedding model, retrieval k, model endpoint (`[llm]`), judge (`[judge]`), CultureTube, app |
| `build_chunks.py` | `notes/` + Wikipedia cache + `manual/*.jsonl` → `chunks.jsonl` |
| `fetch_wikipedia.py` | Fetches Wikipedia abstracts for the titles listed under each topic |
| `load_chroma.py` | Loads `chunks.jsonl` (collection `movement`) and the CultureTube catalog (collection `culturetube`) into `chroma_db/` |
| `rag.py` | The pipeline: follow-up rewrite → retrieval → prompt → Qwen3 via an OpenAI-compatible server → citations → video recommendations |
| `app.py` | The website: the chat, then the dashboard tabs (read-only when online; `--chat-only` leaves them out) |
| `evaluate.py` | Layered evaluation (see `../docs/EVALUATION.md`) |
| `dashboard.py` | Project dashboard (tabs in `app.py`, or alone on :7861): index building, method comparison, evidence trace, automated evaluation (see the main README) |
| `dashboard_viz.py`, `dashboard.css` | The dashboard's SVG charts and styles (no plotting library needed) |
| `audit_notes.py` | Maintenance tool: checks how each note was chunked (missing front matter or headings, tiny or oversized chunks, duplicates) and writes `notes_audit.md`. Run after `build_chunks.py`. |
| `serve_vllm.sh` | Starts vLLM with Qwen3 on a Linux GPU machine |
| `questions/` | The 100-question test set (`seed_questions.md` → `convert.py` → `seed_questions.jsonl`) and `FORMAT.md` |
| `manual/` | Hand-made records loaded by the build: `quotes.jsonl`, `external_links.jsonl`, `people_profiles.jsonl` (+ its review list) |
| `external/` | Cached Wikipedia abstracts and `indian_dances.json` |
| `chroma_db/`, `eval/`, `feedback/` | Generated: vector database, evaluation runs, like/dislike feedback from the chat |

## Rebuild after editing notes

```bash
python3 _rag/build_chunks.py          # notes → chunks.jsonl
python3 _rag/load_chroma.py           # sync ChromaDB (upserts changes, deletes stale chunks)
python3 _rag/evaluate.py --retrieval-only   # check retrieval didn't regress
```

After changing `[embedding].model`, rebuild from scratch with `python3 _rag/load_chroma.py --reset`.

## Adding things

- **A new style or topic:** add a `[topics.<name>]` block with its `tags`, `files`, `headings` and `wikipedia` titles. Every chunk gets a `topic_<name>` true/false field, and the topic appears in the chat's filter.
- **More Wikipedia pages:** add titles to a topic's `wikipedia = [...]`, then run `fetch_wikipedia.py`.
- **Quotes, links, profiles:** one JSON object per line in `manual/*.jsonl`, with fields `text` (required), `title`, `people`, `person_name`, `topics`, `tags`, `url`, `doc_type`, `section`, `updated`.
- **Questions:** edit `questions/seed_questions.md`, run `python3 _rag/questions/convert.py to-jsonl`, and set `status: approved`. Only approved questions are evaluated.
