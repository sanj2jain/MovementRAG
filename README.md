# MovementRAG

A chat assistant for dance and movement knowledge. It answers from a curated knowledge base of 82 notes (styles, history, technique, theory, the body, teaching), cites its sources, says so when the notes don't cover something, and recommends videos from [CultureTube](https://culturetube.netlify.app/). It runs entirely on open-weights models: Qwen3-8B through Ollama on a Mac now, and vLLM on a GPU server later.

```
question ─► rewrite follow-ups ─► ChromaDB "movement" (notes, Wikipedia, profiles)
         ─► top 6 numbered sources ─► Qwen3-8B (Ollama / vLLM, OpenAI-compatible API)
         ─► cited answer  +  ChromaDB "culturetube" ─► 3 recommended videos  ─► Gradio chat
```

**New to the code?** Start with [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). It covers how a question travels through the system, what each file does, the key concepts, Ollama vs vLLM, and where to change what. Every script opens with a comment saying which pipeline step it is.

## Status

### Done

| Area | State |
|---|---|
| Knowledge base | 82 rewritten notes in 14 topic folders under `notes/`, in a neutral informational voice, with personal information removed |
| Chunking | `build_chunks.py` → 1,595 chunks: notes, 242 Wikipedia abstracts, 175 people/organisation profiles with Instagram and Wikipedia links |
| Vector database | ChromaDB with `bge-small` embeddings: `movement` (1,595 chunks) and `culturetube` (6,723 videos) |
| Question set | 100 approved questions with reference answers, key points and gold chunk IDs (`_rag/questions/`) |
| RAG pipeline | `_rag/rag.py`: follow-up rewriting, topic filters, numbered sources, Qwen3 with thinking switched off for chat, streaming, citation parsing |
| Website | `_rag/app.py` (Gradio 6): the chat, with the dashboard's four tabs after it. Chat: streaming answers, sources under each answer, CultureTube videos, topic filter, saved chat history, 👍/👎 feedback, optional login |
| vLLM | `_rag/serve_vllm.sh` for Qwen3-8B (and Qwen3-32B as judge). Switching servers is one setting. |
| Evaluation | `_rag/evaluate.py`, a 4-layer scorecard (retrieval, citations, LLM judge, human calibration). Comparison of strategies in [docs/EVALUATION.md](docs/EVALUATION.md). |
| Dashboard | `_rag/dashboard.py`: index building, method comparison, evidence trace and automated evaluation. Tabs after the chat in `app.py`, or on its own at port 7861. See "The dashboard" below. |
| Retrieval baseline | hit@6 = 1.00, recall@6 = 0.97, MRR = 0.87 on the 90 answerable questions |
| NYU HPC | `hpc/` jobs set up and run on Cloud Bursting (vLLM, Qwen3-8B on an A100) |
| First full evaluation | 100 questions, RAG vs closed book, Qwen3-8B judging itself (`JUDGE=self`). Results in `_rag/eval/` (git-ignored); see below. |

### First full evaluation (2026-12-08)

Job 65426 on NYU HPC; a repeat (job 65375) gave the same numbers within ±0.04. Judge: Qwen3-8B grading its own answers, so treat the judge scores as provisional until the human calibration is done.

| metric | closed book | RAG | Δ (95% CI) |
|---|---|---|---|
| Key-point recall | 0.25 | 0.79 | +0.54 [0.47, 0.62] |
| Faithfulness | 0.45 | 0.95 | +0.50 [0.41, 0.59] |
| Correct behaviour (answer / decline) | 0.28 | 0.59 | +0.31 [0.19, 0.45] |
| Valid citations | — | 1.00 | |
| Latency (s) | 3.4 | 2.4 | −1.0 |

Weak spots: `person` questions (correct behaviour 0.14, n = 7), unanswerable questions (faithfulness 0.63: the model sometimes answers from loosely related sources instead of declining, e.g. q092 Alarippu, q093 Rennie Harris), and `synthesis` questions (recall@6 0.83).

### To do, in order

1. **Calibrate the judge.** Fill in the `human_*` columns of `_rag/eval/20261208-065137-job65426-rag/human_labels.csv` (20 sampled answers), then run `python3 _rag/evaluate.py --agreement <that file>` to see how far the self-judge can be trusted. Re-run the full evaluation with the Qwen3-32B-AWQ judge (`hpc/eval.sbatch` without `JUDGE=self`, 2 × A100).
2. **Fix what the scorecard shows.** Start with declining on unanswerable questions and the `person` questions. Tune the system prompt, `k` and `max_distance` in `rag_config.toml`, or add missing notes. Re-run after each change, and keep a change only if no layer gets worse.
3. **Grow the test set.** Add ~10 each of false-premise, partial and unanswerable questions, 20–30 questions in casual wording, and 10–15 multi-turn conversations. Freeze ~30 questions as a held-out split before any training.
4. **Bring HPC results home after each run.** Download `movementrag-results.zip` from Jupyter and run `./hpc/sync.sh unpack <zip>` ([docs/HPC.md](docs/HPC.md)).
5. **Deploy on a GPU.** Run vLLM + `app.py` on a Linux machine with an NVIDIA GPU (≥ 24 GB). Add `APP_USERNAME`/`APP_PASSWORD`, put it behind HTTPS (for example a reverse proxy at `chat.culturetube.org`), and serve Qwen3-32B as the judge.
6. **Optional fine-tuning.** Write the generator for `sft.jsonl`/`dpo.jsonl` (FORMAT.md section 4; not built yet), train a LoRA on Qwen3-8B with TRL, compare it with the base model using `evaluate.py` plus pairwise A/B, and serve the adapter with vLLM `--enable-lora`.
7. **CultureTube integration, next steps.** Video deep links (`v=<id>`) are live and the chat's video links now open in CultureTube's player; the site's "Ask the library" button goes live once `chat-url` is set. Next: embed the chat on topic pages, and index transcripts so videos become citable with timestamps ([docs/CULTURETUBE.md](docs/CULTURETUBE.md)).
8. **Housekeeping.** Keep pushing to GitHub: `notes/`, `_rag/questions/` and `_rag/manual/` are the only hand-made data and exist nowhere else.

## Quick start (Mac)

```bash
cd ~/Documents/GitHub/MovementRAG
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # already done once
source .venv/bin/activate

# 1. Vector database (≈45 s; rerun after editing notes or the CultureTube catalog)
python3 _rag/build_chunks.py
python3 _rag/load_chroma.py

# 2. The model (once): install Ollama from ollama.com, then
ollama pull qwen3:8b

# 3. Website → http://127.0.0.1:7860 (the chat, then the dashboard tabs)
python3 _rag/app.py

# 4. Evaluation
python3 _rag/evaluate.py --retrieval-only       # no model needed
python3 _rag/evaluate.py                        # full scorecard → _rag/eval/<timestamp>/report.md

# 5. Dashboard on its own → http://127.0.0.1:7861 (the same tabs, without the chat)
python3 _rag/dashboard.py
```

Quick check from the terminal: `python3 _rag/rag.py "what is the ginga in capoeira?"`.

## The dashboard

The dashboard's four tabs come after the chat in `python3 _rag/app.py` (http://127.0.0.1:7860); `python3 _rag/dashboard.py` opens them on their own at http://127.0.0.1:7861. It reuses `rag.py` and `evaluate.py`, so its numbers are the same ones the chat and the reports use. A status line at the top shows whether the answer model, the judge and ChromaDB are reachable.

| Tab | What it shows | What you can do there |
|---|---|---|
| **1 · Index building** | Notes, chunks and vectors; whether ChromaDB matches `chunks.jsonl` and whether notes changed since the last build; chunks by document type and topic; chunk lengths; every note with its chunk count and how many test questions use it | Rebuild (`build_chunks.py` → `load_chroma.py` → `audit_notes.py` → retrieval check) with a live log; search and open any chunk with its metadata |
| **2 · Method comparison** | Retrieval methods on the 90 answerable test questions, computed live: dense (bge-small), the chat's own pipeline (distance cut-off + de-duplication), BM25 keywords, hybrid (reciprocal rank fusion) and dense + topic filter. Recall/hit/nDCG@k for k = 1–20, a table with 95% CIs and a per-question-type breakdown. Below that, saved runs side by side and a paired comparison (Δ, bootstrap CI and sign test, as `evaluate.py --compare`) | Pick up to four runs from `_rag/eval/`, or any two for the paired test |
| **3 · Evidence trace** | One question through the pipeline: all 20 candidates with distance and why each was kept or dropped, the exact prompt, the answer with each `[n]` linked to its source, CultureTube picks, and a claim-by-claim groundedness check by the judge. Or any question of a saved run: retrieved chunks marked cited, the answer, key points and claims as judged, next to another run's answer | Change k, max distance and topic filter and re-trace; filter saved runs to misses, wrong behaviour or unsupported claims |
| **4 · Automated evaluation** | Every run in `_rag/eval/` (including HPC runs after `hpc/sync.sh unpack`), a trend of full judged RAG runs, and a per-run report: headline metrics with CIs, a scorecard by question type, the weakest answers, retrieval misses, and judge-vs-human agreement once `human_labels.csv` is filled in | Start `evaluate.py` (retrieval only, RAG without or with the judge, closed book, or RAG vs closed book with the paired comparison) with a live log and a Stop button |

First results from the method comparison (bge-small index, k = 6): dense retrieval and the chat pipeline score the same (recall@6 0.969, MRR 0.872), the cut-off and de-duplication drop nothing that matters on this set. BM25 alone is weaker (recall@6 0.928, MRR 0.790). Hybrid (dense + BM25) puts the gold chunk higher (MRR 0.890) with recall@6 slightly lower (0.957). That difference is within the confidence intervals, so it's worth testing in a full judged run before switching. Restricting to the question's first topic hurts (recall@6 0.924), because some gold chunks are tagged with a different topic.

**Online it is read-only.** On a share link, on another `--host` or on a Hugging Face Space, the dashboard tabs hide the rebuild and run-evaluation buttons (and refuse those calls), and the groundedness check appears only if a hosted judge is set (`JUDGE_BASE_URL`, `JUDGE_MODEL`). Everything else works: the index, the method comparison, retrieval traces, generated answers and all saved runs. It does show the test questions with their reference answers and every evaluation result, so keep it behind a login or in a private Space while the test set should stay unpublished, or leave it out with `--chat-only`. `dashboard.py` on its own still refuses `--host`/`--share` without `APP_USERNAME`/`APP_PASSWORD`.

## Putting it online

**Now: a share link from the Mac.** `./deploy/share.sh` runs the website (chat + read-only dashboard; `./deploy/share.sh --chat-only` for the chat alone) with Qwen3-8B in Ollama and prints a public `https://<random>.gradio.live` link. It costs nothing, but works only while the script runs and the Mac is awake, changes on every start, and expires after a week. Set `APP_USERNAME`/`APP_PASSWORD` in `.env` so only people you give the login to can use it.

**Later: a Hugging Face Space.** Gradio Spaces now need a PRO subscription (only static Spaces are free, as of 2026-12-08), and no Inference Provider serves Qwen3-8B, so a Space would use `Qwen/Qwen3-30B-A3B` with pre-paid credits. See [docs/DEPLOY.md](docs/DEPLOY.md):

```bash
./deploy/build_space.sh                 # or --chat-only, without the dashboard and its data
.venv/bin/hf upload <your-username>/<space-name> build/space . --repo-type space
```

## Moving to vLLM (Linux + NVIDIA GPU)

On NYU HPC Cloud Bursting (the course's cluster), use the ready-made jobs in `hpc/` instead: [docs/HPC.md](docs/HPC.md).

```bash
pip install -r requirements-vllm.txt
./_rag/serve_vllm.sh                                   # Qwen/Qwen3-8B on :8000  (QUANT=fp8 for ~12 GB GPUs)
MODEL=Qwen/Qwen3-32B PORT=8001 QUANT=fp8 ./_rag/serve_vllm.sh   # optional stronger judge

LLM_BASE_URL=http://<host>:8000/v1 LLM_MODEL=Qwen/Qwen3-8B python3 _rag/app.py --host 0.0.0.0
JUDGE_BASE_URL=http://<host>:8001/v1 JUDGE_MODEL=Qwen/Qwen3-32B python3 _rag/evaluate.py --workers 8
```

Every script talks to an OpenAI-compatible endpoint, so Ollama, vLLM, llama.cpp and MLX servers are interchangeable. Set them with environment variables (above) or permanently in `[llm]` / `[judge]` in `_rag/rag_config.toml`.

## Credentials

| What | When you need it |
|---|---|
| Nothing | Building chunks, ChromaDB, embeddings, Wikipedia, the chat app and evaluation with Ollama on the Mac |
| `LLM_API_KEY` | Only if your vLLM server is reachable from the internet. The same value is used by `serve_vllm.sh` (`--api-key`) and the app. |
| `APP_USERNAME`, `APP_PASSWORD` | Optional login for the chat website |
| Hugging Face token (`HF_TOKEN`) | Only for gated models (Llama, Gemma) or uploading datasets. Qwen3 doesn't need one. |
| GPU cloud account | When you move to vLLM, unless you have your own NVIDIA machine |

Keep keys in environment variables or in a `.env` file in the repo root, never in the scripts. `.env` is git-ignored, and `hpc/sync.sh` never copies it, so each machine keeps its own. Create it by hand (`chmod 600 .env`) with the lines you need:

```bash
LLM_API_KEY=        # vLLM's --api-key; any value for Ollama. Random value: openssl rand -hex 24
APP_USERNAME=       # chat login; leave both empty for no login on the Mac
APP_PASSWORD=
```

`_rag/rag.py` and every job in `hpc/` read it, and a variable set in the shell overrides it for one command. On the cluster, the "Create .env" cell of `hpc/MovementRAG.ipynb` writes one with random values, and `hpc/chat.sbatch` refuses to start without all three. Optional cluster settings (`MOVEMENTRAG_WORK`, `OVERLAY_TEMPLATE`, `OS_IMAGE`) are explained in [docs/HPC.md](docs/HPC.md).

## Folder layout

| Folder | Contents |
|---|---|
| `notes/` | The knowledge base: 82 notes in 14 topic folders. The only folder that gets chunked. |
| `_rag/` | Pipeline, chat app, evaluation, dashboard, vLLM script, question set, config. See [_rag/README.md](_rag/README.md). |
| `hpc/` | Slurm jobs and the Jupyter notebook for NYU HPC Cloud Bursting (setup, evaluation, chat on a GPU). See [docs/HPC.md](docs/HPC.md). |
| `deploy/` | `share.sh` (share link from the Mac) and `build_space.sh`, which stages the website for Hugging Face Spaces. See [docs/DEPLOY.md](docs/DEPLOY.md). |
| `docs/` | [ARCHITECTURE.md](docs/ARCHITECTURE.md) (how it all fits together), [EVALUATION.md](docs/EVALUATION.md) (strategies compared, recommended scorecard), [CULTURETUBE.md](docs/CULTURETUBE.md) (video recommendations, citations, site ideas), [HPC.md](docs/HPC.md), [DEPLOY.md](docs/DEPLOY.md), plus the talk drafts [ARTICLE.md](docs/ARTICLE.md) and [MOTIVATION_REPORT.md](docs/MOTIVATION_REPORT.md) |
| `requirements.txt` | App, retrieval and evaluation dependencies (Mac or Linux) |
| `requirements-vllm.txt` | The vLLM model server (Linux + NVIDIA only) |

### Topic folders in `notes/`

| Folder | Notes |
|---|---|
| `waacking/` | Waacking and Punking, Viktor Manoel, En Lai, Manish, Michael Don Harris |
| `hip-hop-and-street/` | Hip-Hop Dance History and Technique, Street Styles and Competitive Scene, Street Dance Authenticity and Social Media, Hip-Hop Steps List, House Step List, Heels Dance, Big Dance Centre PDSP |
| `contemporary-and-modern/` | Contemporary and Modern Dance, Butoh, Postmodern, Expressionist and Experimental Dance, Contemporary Technique Class Notes |
| `jazz-and-ballet/` | Ballet and Jazz, Jazz Dance History |
| `indian-dance/` | Indian Classical Dance Overview, Indian Dance Forms, Kathak, Odissi, Mohiniattam, Classicization of Indian Dance, Ashtanayika Modern Relevance, Indian Folk Dances, Masks in Indian Dance-Drama, Sangeet Natak Akademi, Mohan Khokar, Ranjana Dave, Dance Festivals in India |
| `world-dance/` | Dance Styles of the World, African Dance Forms, African Spiritual Traditions, Asian Dance Forms, Capoeira, Latin American Dance Forms, Caribbean Dances, Danza de los Diablos |
| `theory-and-anthropology/` | Dance Theory and Anthropology, Dance Anthropology Methods, Why We Dance, The Technique Problem, Universal Dance Theory, Introduction to Dance Theory, History and Categorisation of Dance, Language of Dance, Dance Documentation, Labanotation as Dance Notation, Dance Research Topics and References, Notable Pioneers and Companies, Dance References |
| `body-and-training/` | Anatomy, Yoga and Conditioning, Anatomy Basics, Body Physiology Syllabus, Somatics, Breath in Movement, Dance Movement Therapy, Movement Training |
| `choreography-and-improvisation/` | Improvisation Tools, Choreography Philosophy, Parth Sethi |
| `musicality/` | Musicality for Dancers, Psytrance and Techno for Dancers |
| `performance-and-storytelling/` | Storytelling in Dance, Character Studies, Method Acting, Cabaret and Physical Theatre, Mansi Kumari, Aarman |
| `philosophy/` | Movement Overview, Movement Philosophy, Movement Lifestyle, Purpose and Intention in Dance, Language of the Self, The Infinite Artiste, Ragini Bhajanka |
| `pedagogy/` | Teaching Dance to Children, Professional Dance Training Programs, Mentoring in Art, BA Dance University Curriculum |
| `arts-movements/` | Artistic Revolutions (incl. Fluxus), French Surrealism |

## Conventions

- Each note starts with front matter (`tags`, `updated`) and a one-paragraph introduction, and is written in a neutral, informational voice. Teachers' and pioneers' words are kept as attributed quotes.
- Links use Obsidian `[[Note Title]]` syntax.
- After editing notes: `python3 _rag/build_chunks.py && python3 _rag/load_chroma.py && python3 _rag/evaluate.py --retrieval-only`.
