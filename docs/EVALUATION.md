# Evaluating MovementRAG

MovementRAG answers questions in two steps: it **retrieves** numbered chunks from the notes, then an open-weights model (Qwen3-8B) **writes** a cited answer from them. Each step can fail on its own. Retrieval can miss the right chunk. The model can ignore a good chunk, invent facts, cite the wrong source, or answer when it should say "my notes don't cover this". A useful evaluation scores each failure separately, so a low number points to the step that needs fixing.

The test set is the 100 approved questions in `_rag/questions/seed_questions.jsonl`. Each one has a question type, a reference answer, 2–5 key points, and the IDs of the chunks that contain the answer. Ten of the questions are unanswerable on purpose.

## 1. The options compared

| # | Strategy | What it measures | Needs | Cost per run | Strengths | Weaknesses | Fit here |
|---|---|---|---|---|---|---|---|
| 1 | **Retrieval metrics** (hit@k, recall@k, MRR, nDCG@k) | Whether the right chunks reach the model, and how high they rank | Gold chunk IDs per question (already in the set) | Seconds, no LLM | Deterministic and free. Isolates retrieval from generation. Run it after every change to notes, chunking or embeddings. | Ignores the answer. Can look too good if the questions reuse the notes' own wording. | **Essential**, the foundation layer |
| 2 | **Lexical overlap** (exact match, token F1, BLEU, ROUGE-L) | Word overlap between model answer and reference answer | Reference answers | Seconds | Cheap, standard, reproducible | Punishes good paraphrases and rewards copied wording. Correlates poorly with correctness for 60–200-word explanations. | Weak. At most a regression smoke test. |
| 3 | **Embedding similarity** (cosine, BERTScore) | Semantic closeness to the reference answer | Reference answers, an embedding model | Seconds to minutes | Tolerates paraphrase | A fluent but wrong answer still scores high. Can't see missing facts or hallucinations. | Weak |
| 4 | **LLM judge: key-point recall** | Share of the must-have facts the answer states | Key points (already in the set), a judge model | 1 judge call per question | Targets correctness directly, checks each fact separately, gives a meaning-level match without exact wording | The judge can be lenient or biased, so it needs calibration (see #10) | **Essential**, measures correctness |
| 5 | **LLM judge: holistic score** (1–5 rating or "is it correct?") | Overall quality impression | A judge model | 1 call | Quick to set up | Vague and unstable scores that drift with prompt wording, and they don't say what's wrong | Weak. #4 is the precise version. |
| 6 | **Faithfulness / groundedness** (claims checked against the retrieved sources) | Whether every claim is supported by the provided chunks, i.e. hallucination | A judge model (or an NLI model) | 1 call | Catches invented facts, even true ones the notes don't contain. That matters for a "notes-only" assistant. | Claim-splitting quality depends on the judge | **Essential**, measures trust |
| 7 | **RAGAS-style framework** (faithfulness, answer relevancy, context precision/recall as a library) | #1 + #6 + relevancy, packaged | The `ragas` library and an LLM configured for it | Several calls per question | Standard names, ready-made | Defaults to OpenAI models and adds a heavy dependency. Hard to inspect its prompts. Answer-relevancy embeddings add noise. | Optional. The same ideas are implemented here with plain prompts on your own judge. |
| 8 | **Citation checks** (valid numbers, cites when it should, cites a gold chunk) | Whether the [n] markers are real and point to relevant sources | Gold chunk IDs | Free, rule-based | Deterministic. Catches broken [7]-of-6 citations and uncited answers. | "Cites a gold chunk" is a soft signal, because another retrieved chunk may also support the claim | **Essential, cheap** |
| 9 | **Behavior tests by question type** (decline on unanswerable, correct a false premise, flag a partial answer) | Whether the model says "not in my notes" instead of guessing | Question types (already in the set), a judge model | Part of #4's call | Directly tests the most damaging failure, a confident made-up answer. A distance threshold only partly does this: unanswerable questions' nearest chunks (0.29–0.45) overlap the answerable ones (up to 0.35), so a threshold that catches most of them also rejects some valid questions (`report/`, section 7.4). | Only 10 unanswerable, 0 false-premise and 0 partial questions so far | **Essential.** Grow these question types. |
| 10 | **Human evaluation** (you rate a sample) | Ground truth on correctness, tone and usefulness | Your time (~20 answers ≈ 30 min) | Slow | The only check on the judge itself | Doesn't scale and isn't repeatable on every change | **Essential, sampled**: calibrates #4, #6 and #9 |
| 11 | **Pairwise preference** (A vs B, by you or a judge) | Which of two system versions is better | Two systems, a rater | 1 call or rating per pair | The most sensitive way to compare versions. Produces the `chosen`/`rejected` pairs for DPO training. | Gives no absolute score, and judges have position bias (swap the order to control for it) | Later, when comparing fine-tuned vs base models |
| 12 | **Multi-turn eval** (follow-up rewrite accuracy, answer quality in conversation) | Whether "who renamed it?" retrieves correctly after a previous turn | Conversation records (the FORMAT.md `c001` layout) | Like #1 + #4 per turn | Tests what the chat site actually does | No conversation set exists yet | Next step after the single-turn set |
| 13 | **Operational** (time to first token, tokens/s, throughput, memory) | Whether the site feels fast and how many users a GPU serves | vLLM's benchmark tools or timing logs | Minutes | Needed to size the vLLM machine | Says nothing about quality | Run once per deployment change |

## 2. Recommended strategy: a layered scorecard

Use the strategies marked **essential** together, in four layers. A drop in any one layer tells you which step to fix.

| Layer | Metrics | Tool | When to run | Target |
|---|---|---|---|---|
| **1. Retrieval** | hit@6, recall@6, MRR, nDCG@6 | `evaluate.py --retrieval-only` (no model needed) | After every change to notes, chunking, embeddings or k | hit@6 ≥ 0.95, MRR ≥ 0.80 |
| **2. Citations** (rules) | citations valid, cites when expected, cited-gold rate | `evaluate.py` | Every full run | valid = 1.00, cites when expected ≥ 0.95 |
| **3. Judge** (open-weights LLM) | key-point recall, faithfulness, behavior correct | `evaluate.py` with `[judge]` set | Every prompt, model or fine-tune change | key-point recall ≥ 0.80, faithfulness ≥ 0.90, behavior ≥ 0.90 (≥ 0.95 on unanswerable) |
| **4. Human calibration** | Agreement between you and the judge | `--human-sample 20`, then `--agreement` | When the judge model or judge prompts change | behavior agreement ≥ 0.85, key-point MAE ≤ 0.15 |

Why this combination:

- **It matches how the data was built.** The question set already has the three ingredients this needs: gold chunk IDs (layer 1), key points (layer 3) and question types (layer 3 behavior). Lexical and embedding metrics would use only the reference answer, which is the weakest of the three signals.
- **It separates retrieval errors from generation errors.** If layer 1 is fine and key-point recall is low, the model is the problem (prompt, model size, fine-tuning). If layer 1 drops, fix the notes or the chunking first.
- **It stays open-weights and local.** Every layer runs on Ollama now and on vLLM later. Nothing calls a closed API.
- **It keeps the judge honest.** LLM judges are useful but not neutral. Two rules help: use a **stronger judge than the model being graded** (Qwen3-32B on vLLM judging Qwen3-8B), and **check it against your labels** (layer 4). Until you've done layer 4, treat judge numbers as relative (version A vs version B), not as absolute truth.

### Judge setup

- **Model:** `[judge]` in `_rag/rag_config.toml`. For quick local runs, the default is the same `qwen3:8b`. For real numbers, serve `Qwen/Qwen3-32B` on vLLM: `MODEL=Qwen/Qwen3-32B PORT=8001 QUANT=fp8 ./_rag/serve_vllm.sh`. Then run `JUDGE_BASE_URL=http://<host>:8001/v1 JUDGE_MODEL=Qwen/Qwen3-32B python3 _rag/evaluate.py`.
- **Settings:** temperature 0, and the judge may reason (`disable_thinking = false`). The reasoning is stripped before the JSON is read.
- **Two focused prompts per answer:** one call grades **correctness** (each key point covered? the expected behavior for the question type?), and one grades **groundedness** (split the answer into claims, check each against the numbered sources). Separate small calls are more reliable than one long rubric, especially with mid-size judges.

## 3. What `evaluate.py` does

```bash
python3 _rag/evaluate.py --retrieval-only           # layer 1 (no model server needed)
python3 _rag/evaluate.py                            # layers 1–3 on all 100 approved questions
python3 _rag/evaluate.py --workers 8                # parallel requests; use with vLLM
python3 _rag/evaluate.py --types unanswerable       # one question type
python3 _rag/evaluate.py --human-sample 20          # also write human_labels.csv
python3 _rag/evaluate.py --agreement _rag/eval/<run>/human_labels.csv   # layer 4 after you fill it in
python3 _rag/evaluate.py --no-retrieval             # baseline A: same model, no sources (section 5)
python3 _rag/evaluate.py --compare _rag/eval/<A> _rag/eval/<B>          # paired comparison → <B>/compare.md
```

Each run writes `_rag/eval/<timestamp>/`:

| File | Contents |
|---|---|
| `eval.jsonl` | One record per question: the master record from the question set, plus `model_answer`, `retrieved_ids`, `ranked_ids`, every score, the judge's key-point verdicts and any unsupported claims. This is the FORMAT.md eval layout. |
| `summary.json` | Averages per question type and overall, each with `_n` (questions measured) and `_ci` (95% bootstrap interval) |
| `run.json` | What was run: mode, k, embedding, retrieval settings, model and endpoint, sampling settings, the system prompt, the judge |
| `compare.md` | (with `--compare`, written into run B) paired differences, intervals and sign tests |
| `report.md` | The scorecard table, retrieval misses, the 10 weakest answers with the claims the judge rejected, and errors |
| `human_labels.csv` | (with `--human-sample`) Answers next to the judge's verdicts, with empty columns for your verdicts |

### Metric definitions

| Metric | Definition |
|---|---|
| hit@k | 1 if any gold chunk is in the top k results, else 0 |
| recall@k | Share of a question's gold chunks found in the top k |
| MRR | 1 / rank of the first gold chunk in the top 20 (0 if none) |
| nDCG@k | Rank-discounted gain of gold chunks in the top k, normalised by the ideal ordering |
| citations_valid | 1 if every [n] in the answer refers to a source that was actually provided |
| cites_when_expected | For answerable types, 1 if the answer cites at least one source |
| cited_gold_rate | Share of cited sources that are gold chunks (diagnostic, not a hard target) |
| keypoint_recall | Key points the judge marks as stated ÷ all key points |
| faithfulness | Claims supported by the sources ÷ all claims in the answer |
| behavior_correct | The judge's verdict on the expected behavior: answer with citations; decline on unanswerable; correct a false premise; say what's missing on partial |
| declined | 1 if the judge classed the answer as a refusal ("the notes don't cover it" / "I don't know") |
| latency_s | Wall time for one answer (retrieval + generation) |

## 4. Results so far

### Retrieval (layer 1)

2026-12-01, re-checked 2026-12-08 with the same numbers; `bge-small` embeddings, k = 6, 100 approved questions (90 answerable):

| Group | n | hit@6 | recall@6 | MRR | nDCG@6 |
|---|---|---|---|---|---|
| All answerable | 90 | 1.00 | 0.97 | 0.87 | 0.87 |
| synthesis | 6 | 1.00 | 0.83 | 0.78 | 0.70 |

Retrieval finds a gold chunk for every answerable question, so the remaining risk is in generation. Synthesis questions, which need several notes, rank lowest. **Caveat:** many questions were written while looking at the notes, so they share wording with them, and real users will phrase things differently. Add 20–30 questions in your own casual wording before trusting these numbers.

### First full scorecard (layers 1–3), 2026-12-08

NYU HPC job 65426: Qwen3-8B (bf16, vLLM on an A100), k = 6, 100 questions, closed book (A) vs RAG (B) with the paired comparison from section 5. The judge was **Qwen3-8B grading its own answers** (`JUDGE=self`), so layer 3 is provisional until the human calibration (layer 4) is done. A repeat run (job 65375) gave the same numbers within ±0.04.

| metric | n | closed book | RAG | Δ (95% CI) | RAG better / worse |
|---|---|---|---|---|---|
| Key-point recall | 96 | 0.25 | 0.79 | +0.54 [0.47, 0.62] | 80 / 4 |
| Faithfulness | 78 | 0.45 | 0.95 | +0.50 [0.41, 0.59] | 60 / 2 |
| Correct behaviour | 86 | 0.28 | 0.59 | +0.31 [0.19, 0.45] | 34 / 7 |
| Valid citations | 100 | — | 1.00 | | |
| Latency (s) | 100 | 3.4 | 2.4 | −1.0 [−1.19, −0.74] | |

Every quality interval excludes 0, so retrieval clearly helps. RAG is also faster, because grounded answers are shorter.

**By question type (RAG run):**

| type | n | key-point recall | faithfulness | correct behaviour | note |
|---|---|---|---|---|---|
| comparison | 9 | 0.94 | 0.96 | 0.89 | strongest type |
| explanatory | 29 | 0.82 | 1.00 | 0.68 | |
| factual | 36 | 0.71 | 0.99 | 0.56 | faithful, but often misses a listed key point |
| synthesis | 6 | 0.75 | 1.00 | 0.50 | lowest recall@6 (0.83): needs several notes |
| person | 8 | 0.77 | 1.00 | **0.14** | weakest behaviour score |
| unanswerable | 10 | | **0.63** | 0.80 | answers from loosely related sources instead of declining |

**What the scorecard shows:**

1. **Unanswerable questions are the main failure.** For q092 (Alarippu) the model wrote a fluent, cited answer that its source didn't support. For q093 (Rennie Harris Puremovement) it said the sources don't cover it and then inferred an answer anyway. A cited wrong answer is worse than no answer, so this is the first thing to fix (system prompt, `max_distance`).
2. **The self-judge is inconsistent.** On unanswerable questions it marked behaviour correct 8 times in 10, yet `declined` is 0.00 for every type: by its own classification the model never declined. Several answers that are faithful and look right were also marked "behaviour wrong" (q004, q016). This is exactly what layer 4 is for: fill in `human_labels.csv` and run `--agreement` before trusting behaviour scores, then re-run with the Qwen3-32B judge.
3. **Small groups give wide intervals.** Person (n = 8), synthesis (n = 6) and unanswerable (n = 10) are too small to compare changes reliably, which is another reason to grow the question set (section 6).

**Not yet measured:** the human calibration (layer 4), a judge other than the model itself, and the 4-bit Ollama `qwen3:8b` that the Mac demo uses (`deploy/share.sh`). Answers there can differ slightly from the bf16 model evaluated here.

## 5. Baseline and uncertainty

**Closed-book baseline (system A).** `evaluate.py --no-retrieval` asks the same model the same questions with no sources, under `[llm].closed_book_prompt` (the chat rules without citations). Comparing it with the normal run answers "does retrieval help?". Two details make the comparison fair:

- **Faithfulness means "supported by the corpus".** Retrieval still runs in closed-book mode, but only the judge sees the chunks: it checks the answer's claims against the same top-k chunks the RAG run would have used. A true fact that the notes don't contain counts as unsupported in both runs.
- **Unanswerable questions are not scored for behaviour in closed-book mode.** They are outside the *notes*, not unknowable ("Who won Red Bull BC One in 2025?"), so a closed-book model answering them correctly isn't wrong. `behavior_correct` is left empty for them; compare the `declined` rate instead (the share of answers the judge classed as refusals).

**Confidence intervals.** Every mean in `summary.json` and `report.md` comes with a 95% percentile bootstrap interval over questions (2,000 resamples, fixed seed) and the number of questions it was measured on. With 6 synthesis or 10 unanswerable questions the intervals are wide, which is the honest answer.

**Paired comparison.** `evaluate.py --compare <run A> <run B>` matches the two runs question by question and writes `compare.md` into run B: each metric's mean in A and B, the mean per-question difference B − A with a 95% paired bootstrap interval, how many questions got better, worse or stayed equal, and a two-sided exact sign test. Pairing removes question difficulty from the comparison. Treat a difference as real only if its interval excludes 0. It works for any two runs: closed book vs RAG, `k=3` vs `k=6`, or two generator models.

`hpc/eval.sbatch` does all of this in one job: closed book first, then RAG, then the comparison.

## 6. Making the evaluation stronger

1. **Add the missing question types.** There are no false-premise or partial questions yet, and only 10 unanswerable ones. Aim for about 10 of each. These are the cases where a RAG assistant most often fails confidently.
2. **Hold out a test split.** Before any fine-tuning, freeze about 30 questions (spread across notes and types) as `eval` only, and train only on the rest (FORMAT.md section 4).
3. **Add conversations.** Write 10–15 multi-turn records (FORMAT.md `c001` layout) to test follow-up rewriting, which the chat site depends on.
4. **Track runs over time.** Keep each run's `summary.json`. Compare before and after every change, and keep a change only if layers 1–3 don't regress.
5. **Use pairwise A/B for model choices.** When comparing Qwen3-8B with a fine-tuned version, also ask the judge "which answer is better?" with the order swapped. The preferred and rejected answers become DPO training pairs.
