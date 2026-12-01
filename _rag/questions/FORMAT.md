# MovementRAG Q&A format

Three things live here: **what kinds of questions to write**, **how one Q&A record is stored**,
and **how a good answer looks**, including in multi-turn chats.

---

## 1. Question types

A good set mixes types, so the model learns different jobs, not one pattern.
Target mix for 200 questions in brackets.

| Type | What it tests | Example from your notes | Mix |
|---|---|---|---|
| `factual` | Find one fact in one chunk | What was waacking originally called? | 25% |
| `explanatory` | Explain a concept or why | Why can't waacking's arms be separated from its culture? | 20% |
| `person` | What a specific teacher/pioneer said or did | What does Viktor Manoel mean by "waacking is arm, punking is feeling"? | 10% |
| `comparison` | Contrast two things, needs 2+ chunks | How does Horton differ from Graham technique? | 10% |
| `synthesis` | Combine several notes into one view | What do your teachers agree on about musicality? | 5% |
| `personal_practice` | Your own journal / class notes | What did Ranjana Dave ask us to notice in class? | 5% |
| `how_to` | Practical steps or drills | How should I practise the tribhangi? | 5% |
| `false_premise` | Question contains a wrong assumption; model must correct it | Why did Jeffery Daniel invent punking? (he renamed it, didn't invent it) | 5% |
| `partial` | Notes cover only part of it; model answers that part and says what's missing | Who founded waacking, and what are the scores at the 2024 battles? | 5% |
| `unanswerable` | Not in the notes; model must say so, not guess | What are the bols of Rupak taal? | 10% |

**Rules for writing a question**
- Write it the way you'd actually ask it: casual, sometimes vague. Don't copy the note's wording,
  or retrieval becomes too easy and the test is meaningless.
- One question = one need. "What is X and who invented it and when?" is three questions.
- Every answerable question lists the chunk IDs that contain the answer (`source_chunk_ids`).
  That's what lets you score retrieval separately from the answer.
- Unanswerable questions should sound plausible and be close to your topics
  (a nearby style or teacher), not random trivia.
- Split by note: if a note's questions are in the test set, don't train on that note's questions.

---

## 2. Storage: one master record per question

You edit `seed_questions.md` (one readable section per question), then run
`python3 _rag/questions/convert.py to-jsonl` to rebuild `seed_questions.jsonl`, which stores each record as below.
Everything else (SFT, DPO, eval files) is generated from the JSONL.

```json
{
  "id": "q001",
  "question": "What was waacking originally called, and why does that matter?",
  "question_type": "factual",
  "difficulty": "easy",
  "answerable": true,
  "topics": ["waacking"],
  "source_chunk_ids": ["waacking-and-punking__intro__0", "waacking-and-punking__origins-and-history__0"],
  "source_files": ["Waacking and Punking.md"],
  "reference_answer": "Waacking was originally called punking [1][2]. ...",
  "key_points": ["originally 'punking'", "a slur reclaimed with pride", "LGBTQ+ Black and Latino clubs in 1970s LA"],
  "status": "approved"
}
```

- `key_points`: 2–5 facts any correct answer must contain. An LLM judge checks these more
  reliably than ROUGE-L compares wording, and you can write them faster than a full answer.
- `status`: `draft` → `approved` (you checked it) → `rejected` (drop it). Only `approved` is used.

### Multi-turn record

For conversations, store the turns in order. Each user turn after the first gets a
`standalone` version: the follow-up rewritten so it makes sense alone. That's what gets sent to
ChromaDB, because "who renamed it?" retrieves nothing by itself.

```json
{
  "id": "c001",
  "topics": ["waacking"],
  "status": "draft",
  "turns": [
    {"role": "user", "content": "Where did waacking come from?",
     "standalone": "Where did waacking come from?",
     "source_chunk_ids": ["waacking-and-punking__origins-and-history__0"]},
    {"role": "assistant", "content": "Waacking started as punking in gay underground clubs in early-1970s Los Angeles, especially Gino's [1]. ..."},
    {"role": "user", "content": "Who renamed it?",
     "standalone": "Who renamed punking to waacking?",
     "source_chunk_ids": ["waacking-and-punking__origins-and-history__0"]},
    {"role": "assistant", "content": "Jeffery Daniel, who spread it through Soul Train [1]. ..."}
  ]
}
```

Good conversations are 2–4 turns. Useful follow-up patterns:
- **Drill down:** "tell me more about the arms"
- **Pronoun / reference:** "who renamed *it*?", "what did *she* say about that?"
- **Pivot:** "how is that different in house?"
- **Personal link:** "how did Viktor teach that in class?"
- **Correction:** "no, I meant the Soul Train era"

---

## 3. Answer format

### Single answer

1. **Direct answer first**, in 1–2 sentences. No "Great question" or restating the question.
2. **Then 2–4 supporting points**: short paragraphs or bullets, each with a citation.
3. **Cite every claim from the notes** as `[1]`, `[2]`, numbered in the order the sources appear in the prompt.
4. **Length:** 60–200 words. Longer only for `synthesis` and `comparison`.
5. **Keep people's words as quotes**: "Waacking is arm, punking is feeling" [1], not a paraphrase.
6. **Don't add outside knowledge** unless it's labelled: "(not in your notes: ...)".

**Unanswerable:**
> My notes and sources don't cover Rupak taal. The closest I have is the Kathak note on taal in general [1]. If you add a note on it, I can answer.

**Partial:**
> Waacking was created in LA's gay clubs in the early 1970s [1]. Your notes don't have any 2024 battle results.

**False premise:**
> Jeffery Daniel didn't invent the style. It already existed as punking; he renamed it "waacking" and spread it through Soul Train [1].

### In multi-turn conversations

- **Don't repeat the previous answer.** Add what's new; refer back briefly ("as above").
- **Resolve references silently:** if the user asks "who renamed it?", answer "Jeffery Daniel renamed punking..."
  so the answer still makes sense alone.
- **Shorter turns:** follow-ups are usually 40–120 words.
- **Ask one clarifying question only if the question is truly ambiguous**, e.g. "Graham the
  technique or Martha Graham the person?". Otherwise answer the most likely reading.
- **Number citations per turn:** each turn gets its own retrieved sources, numbered from [1] again.

---

## 4. How this becomes training and eval files

| File | Built from | Format |
|---|---|---|
| `sft.jsonl` | approved records + their chunks + 1–2 distractor chunks | OpenAI chat: `{"messages":[system, user(sources + question), assistant]}`; multi-turn = more messages in the same list |
| `dpo.jsonl` | your choice between 2 model answers | `{"prompt":[...], "chosen":[assistant], "rejected":[assistant]}` |
| `eval.jsonl` | held-out approved records | master record + `model_answer` + `retrieved_ids` |

System prompt used for all three:

```
You answer questions about dance and movement using only the numbered sources.
Start with the direct answer. Cite sources as [1], [2]. Keep it under 200 words.
If the sources don't cover the question, say so plainly and don't guess.
```

In multi-turn SFT, only the **last** user turn carries the sources block. Earlier turns stay as plain
text, the way the chat would actually look. Train on all assistant turns: in TRL, set
`assistant_only_loss=True`.
