# How MovementRAG works

A guide to the structure of the project: what each part does, how a question travels through it, and where to change things. Read this first, then open the files in the order of the table in section 3. Every script starts with a comment saying which step it is.

## 1. The idea

A language model like Qwen3 knows a lot, but not *your* notes, and when it doesn't know something it tends to guess. **Retrieval-augmented generation (RAG)** fixes both problems. For every question we:

1. **retrieve**: search the notes for the few passages most relevant to the question, then
2. **generate**: give those passages to the model with the rule "answer only from these, cite them as [1], [2], and say so if they don't cover it".

The model becomes a writer working from a source pack, not a memory. Every answer can be checked against its numbered sources.

## 2. Two phases

```
 BUILD TIME (run when notes change)                    QUESTION TIME (every chat message)
 ───────────────────────────────────                   ─────────────────────────────────────────
 notes/*.md ──┐                                         "Who renamed punking to waacking?"
 Wikipedia ───┼─► build_chunks.py ─► chunks.jsonl              │
 manual/*.jsonl┘   (cut into ~250-word pieces,                 ▼  rag.py
                    add labels + metadata)              rewrite follow-up → embed question
                          │                                     │
                          ▼                                     ▼
                   load_chroma.py ──────────────────►  ChromaDB: 6 nearest chunks  ──►  numbered sources
                   (embed with bge-small, store in               │
                    _rag/chroma_db/)                             ▼
 CultureTube videos.json ─► load_chroma.py ─►          prompt = rules + sources + question
                            "culturetube" collection             │
                                                                 ▼
                                                        Qwen3-8B (Ollama / vLLM)  ──►  cited answer
                                                                 │
                                                                 ▼
                                                        + CultureTube videos  ──►  app.py (Gradio)
```

- **Build time** is slow-ish (about a minute) and runs only when the notes, the config or the video catalog change.
- **Question time** takes about a second for retrieval plus however long the model takes to write.
- **Evaluation** (`evaluate.py`) runs question time on 100 known questions and scores the results.

## 3. The files, in pipeline order

| Step | File | Reads | Writes | Job |
|---|---|---|---|---|
| config | `_rag/rag_config.toml` | (you edit it) | | Every setting: chunk size, topics, embedding model, k, model endpoint, judge, CultureTube, app |
| 0 (optional) | `_rag/fetch_wikipedia.py` | Wikipedia API | `_rag/external/wikipedia_topics.json` | Background abstracts for the titles listed per topic |
| 1 | `_rag/build_chunks.py` | `notes/`, Wikipedia cache, `_rag/manual/*.jsonl` | `_rag/chunks.jsonl` | Cuts notes at headings into ≤ 250-word chunks with labels and metadata |
| 2 | `_rag/load_chroma.py` | `chunks.jsonl`, CultureTube `videos.json` | `_rag/chroma_db/` | Embeds chunks and videos into two ChromaDB collections |
| 3 | `_rag/rag.py` | ChromaDB, the model server | | The pipeline for one question: rewrite → retrieve → prompt → answer → citations → videos |
| 4 | `_rag/app.py` | `rag.py`, `dashboard.py` | `_rag/feedback/` | The Gradio website: the chat, then the dashboard tabs (read-only when online) |
| 5 | `_rag/evaluate.py` | `rag.py`, `questions/seed_questions.jsonl` | `_rag/eval/<run>/` | Scores retrieval, citations and answers (judge), plus the human calibration sheet |
| 6 | `_rag/dashboard.py` | `chunks.jsonl`, ChromaDB, `_rag/eval/`, `rag.py`, `evaluate.py` | (starts the scripts above) | Dashboard: index status and rebuilds, retrieval methods and saved runs compared, one question traced through the pipeline, evaluation runs and reports |
| serving | `_rag/serve_vllm.sh` | Hugging Face weights | | Starts vLLM on a GPU machine |
| sharing | `deploy/share.sh` | Ollama, `.env` | | Runs `app.py --share` on the Mac: a temporary public gradio.live link (README, "Putting it online") |
| hosting | `deploy/build_space.sh` | `_rag/`, `chroma_db`, `chunks.jsonl`, questions, `_rag/eval/` | `build/space/` | Stages the website for a Hugging Face Space (needs PRO, see DEPLOY.md) |
| upkeep | `_rag/audit_notes.py` | `chunks.jsonl` | `_rag/notes_audit.md` | Flags notes that chunk badly (no headings, tiny chunks, duplicates) |
| data | `_rag/questions/convert.py` | `seed_questions.md` | `seed_questions.jsonl` | Converts the hand-edited question file into the format scripts read |

`rag.py` is the one to read most carefully. `app.py` and `evaluate.py` are thin layers that call the same pipeline functions, so the website and the evaluation always test the same thing.

## 4. One question, traced

**You type** "Who renamed it?" after asking where waacking came from.

1. **`app.respond()`** receives the message and the chat history, then calls `rag.prepare()`.
2. **`rag.standalone_question()`** sees there's history, so it asks the model (no thinking, temperature 0) to rewrite the question. Result: *"Who renamed punking to waacking?"*. Search only sees this text, and "it" alone would find nothing.
3. **`rag.retrieve()`** embeds that question with bge-small and asks ChromaDB for the 20 nearest chunks. It drops anything farther than `max_distance`, removes duplicates and keeps the first 6, numbered [1]–[6]:
   ```
   [1] 0.179  Waacking (Wikipedia)
   [2] 0.185  Waacking and Punking
   [3] 0.197  Waacking and Punking > Origins and history
   …
   ```
4. **`rag.recommend_videos()`** searches the `culturetube` collection with the question plus the top source titles, then keeps 3 videos (curated ones get a small bonus). Each video links into CultureTube's own player (`https://culturetube.netlify.app/#…&v=<id>`), with related videos from the same topic underneath.
5. **`rag.build_messages()`** assembles what the model reads:
   ```
   system:    You answer questions about dance and movement using only the numbered sources. …
   user:      Where did waacking come from?                ← earlier turns, plain text
   assistant: Waacking started as punking in … [1].
   user:      Sources:

              [1] Waacking (Wikipedia)
              Waacking is a form of street dance …

              [2] Waacking and Punking > Origins and history
              Renamed: "Waacking" (with added 'g') by Jeffery Daniel …

              Question: Who renamed it?  /no_think
   ```
6. **`rag.stream()`** sends this to the model server (`[llm].base_url`). Tokens stream back. `strip_think()` hides any `<think>…</think>` reasoning, and Gradio redraws the message after each token.
7. **`rag.render_extras()`** matches the [n] markers in the finished answer to the sources, then appends the source list and the videos below a `───` line. That line matters: `clean_history()` cuts everything after it, so the next question's prompt contains only the answer, not the UI extras.

## 5. Key concepts

| Term | Meaning here |
|---|---|
| **Chunk** | A passage of ≤ 250 words cut from a note at its headings, with a header like `Kathak > Taal Theory`. The unit that gets searched and cited. |
| **Metadata** | Facts stored with each chunk: `source_file`, `topics`, `topic_waacking: true/false`, `people`, `url`, … Used for filtering and for display, not for meaning-search. |
| **Embedding** | A list of numbers (384 for bge-small) representing a text's meaning. Similar meanings give nearby vectors. |
| **Embedding model** | The small model that makes embeddings (`BAAI/bge-small-en-v1.5`, runs on your CPU). Not the same as the chat model. |
| **Vector database** | ChromaDB: stores chunks with their embeddings and finds the nearest ones to a query fast. Here it's just files in `_rag/chroma_db/`. |
| **Collection** | A table in ChromaDB: `movement` (knowledge) and `culturetube` (videos). |
| **Cosine distance** | How far apart two embeddings are: 0 means the same meaning, larger means less related. Good matches here are about 0.1–0.35. |
| **k / top-k** | How many chunks the model gets per question (6). More gives more coverage but a longer prompt and more distraction. |
| **Gold chunks** | For each test question, the chunk IDs that contain the answer. Retrieval metrics check whether these were found. |
| **System prompt** | The standing instructions sent with every request (in `[llm].system_prompt`). |
| **Citation** | The `[n]` markers that point an answer's claims at numbered sources. |
| **OpenAI-compatible API** | The HTTP format `POST /v1/chat/completions`. Ollama, vLLM, llama.cpp and MLX servers all speak it, so one client library works with all of them. |
| **Thinking mode** | Qwen3 can reason in `<think>…</think>` before answering. It's off for chat (faster, the user never sees it) and on for the judge (better grading). |
| **Streaming** | Receiving the answer token by token so it appears as it is written. |
| **LLM judge** | A second model that grades answers against key points and sources (`[judge]`). |
| **Temperature** | Randomness of the model's word choices. 0.3 for chat, 0 for the judge and the rewrite step. |

## 6. Ollama vs vLLM

Both run open-weights models and expose the same OpenAI-compatible API, so the code doesn't change. They are built for different jobs.

| | **Ollama** | **vLLM** |
|---|---|---|
| Built for | Running a model on your own computer, easily | Serving a model to many users on GPUs, fast |
| Hardware | Mac (Apple silicon via Metal), Windows, Linux, CPU or GPU | Linux with NVIDIA GPUs (also AMD/TPU builds). Not practical on a Mac. |
| Setup | Install the app, `ollama pull qwen3:8b`, done | Python install with CUDA, choose GPU memory, length and quantization flags |
| Model files | Pre-quantized GGUF downloads (`qwen3:8b` ≈ 5 GB, 4-bit) | Original Hugging Face weights (bf16 ≈ 16 GB) or FP8/AWQ/GPTQ versions |
| Many users at once | Handles a few; requests mostly queue | Continuous batching and PagedAttention: dozens of parallel requests on one GPU |
| Extras | Simple model management, works offline | LoRA adapters (`--enable-lora`), guided JSON output, reasoning parser, prefix caching, metrics |
| Best use here | Developing and testing on your Mac, small evaluation runs | The public chat website, fast full evaluations (`--workers 8`), a big judge model, fine-tuned adapters |

One practical consequence: Ollama's `qwen3:8b` is 4-bit compressed, while vLLM serves the full-precision weights. Answers can differ slightly, so **re-run `evaluate.py` after switching** and compare the scorecards.

## 7. Feedback and training (RLHF, DPO, KTO)

The chat's 👍/👎 buttons save rated conversations to `_rag/feedback/`. Whether that's useful for training depends on the method:

| Method | Data it needs | Can 👍/👎 provide it? |
|---|---|---|
| **SFT** (supervised fine-tuning) | Good example answers | 👍 answers, after you check them, can become SFT examples |
| **DPO** (direct preference optimisation) | Pairs: same prompt, a *chosen* answer and a *rejected* answer | Only half. A 👎 gives a rejected answer, but you need a better one for the same prompt: regenerate until it's right, or write it yourself. |
| **KTO** (Kahneman-Tversky optimisation) | Single answers labelled good or bad, no pairs | **Yes**, it's the natural fit for thumbs. TRL has a `KTOTrainer`. |
| **RLHF** (reward model + PPO/GRPO) | Thousands of comparisons to train a reward model | Not at one person's scale. Use DPO or KTO instead. |

Two caveats before feedback is training-ready:

1. **Save the full prompt.** Training must see exactly what the model saw: the retrieved sources, not only the chat text. The current Gradio flagging saves the conversation and the label. Logging each turn's sources and model name too is a small addition.
2. **Volume and quality.** A few hundred checked examples make a useful first DPO or KTO set. The 100 seed questions plus the judge's "weakest answers" (rejected) paired with corrected answers (chosen) are a faster way to start than waiting for feedback.

## 8. Where do I change …?

| I want to … | Change | Then run |
|---|---|---|
| Fix or add knowledge | A note in `notes/` | `build_chunks.py`, `load_chroma.py`, `evaluate.py --retrieval-only` |
| Add a topic to the filter | `[topics.<name>]` in `rag_config.toml` | `fetch_wikipedia.py`, `build_chunks.py`, `load_chroma.py` |
| Make answers shorter, longer or friendlier | `[llm].system_prompt` | restart `app.py`, run `evaluate.py` |
| Give the model more or fewer sources | `[retrieval].k` | `evaluate.py` |
| Use a different model | `[llm].model` (or `LLM_MODEL=…`) | `ollama pull <model>`, restart the app |
| Move to a GPU server | `[llm].base_url` (or `LLM_BASE_URL=…`) | `serve_vllm.sh` on the server |
| Change the embedding model | `[embedding].model` | `load_chroma.py --reset`, `evaluate.py --retrieval-only` |
| Turn off or tune video recommendations | `[culturetube].k`, `max_distance` | restart the app |
| Add test questions | `_rag/questions/seed_questions.md` | `questions/convert.py to-jsonl` |

## 9. Data formats

**A chunk** (`_rag/chunks.jsonl`, one per line):

```json
{"id": "kathak__taal-theory-teentaal-the-16-beat-cycle__0",
 "document": "Kathak > Taal Theory > Teentaal, The 16-Beat Cycle\n\nThe most common taal in Kathak: …",
 "metadata": {"source_file": "notes/indian-dance/Kathak.md", "title": "Kathak",
              "section": "Taal Theory > Teentaal, The 16-Beat Cycle", "doc_type": "topic",
              "topics": "indian", "primary_topic": "indian", "topic_indian": true, "topic_waacking": false,
              "people": "", "url": "", "word_count": 62, "…": "…"}}
```

**A test question** (`_rag/questions/seed_questions.jsonl`): `id`, `question`, `question_type`, `answerable`, `source_chunk_ids` (gold), `reference_answer`, `key_points`, `status` (see `_rag/questions/FORMAT.md`).

**A video** (ChromaDB `culturetube`): searchable text `title | topic | subcategory | category | type | channel: …`, with metadata `url`, `title`, `channel`, `duration`, `category`, `subcategory`, `topic`, `curated`.

**An evaluation record** (`_rag/eval/<run>/eval.jsonl`): the test question plus `model_answer`, `retrieved_ids`, `ranked_ids` and every score (`hit@6`, `mrr`, `citations_valid`, `keypoint_recall`, `faithfulness`, `behavior_correct`, …).
