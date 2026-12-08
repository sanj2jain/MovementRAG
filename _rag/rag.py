#!/usr/bin/env python3
"""STEP 3, THE HEART OF THE SYSTEM: answer one question. Used by the chat app and the evaluation.

What "RAG" (retrieval-augmented generation) means here: the model doesn't answer from memory.
For each question we first *retrieve* the most relevant passages from your notes, then ask the
model to *generate* an answer using only those passages, citing them as [1], [2].

    question ─► standalone rewrite (follow-ups only) ─► ChromaDB "movement" ─► numbered sources
             ─► Qwen3 via any OpenAI-compatible server (Ollama now, vLLM later) ─► cited answer
             ─► ChromaDB "culturetube" ─► video recommendations

One question, step by step (function names in brackets):
  1. "Who renamed it?" after a chat about waacking is rewritten to "Who renamed punking to
     waacking?" so the search knows what "it" is                            [standalone_question]
  2. The question is embedded and the 6 closest chunks are fetched from ChromaDB   [retrieve]
  3. The prompt is assembled: system rules + earlier turns + "Sources: [1] … [6]" + question
                                                                              [build_messages]
  4. Qwen3 writes the answer, streamed token by token; its hidden <think> reasoning
     is removed                                                     [stream / complete, strip_think]
  5. The [n] markers are matched back to sources, and 3 CultureTube videos are added
                                                        [Turn.cited, recommend_videos, render_extras]

Settings live in rag_config.toml ([embedding], [retrieval], [llm], [judge], [culturetube]).
Quick test from the command line:

    python3 _rag/rag.py "who renamed punking to waacking?"
"""
from __future__ import annotations

import json
import os
import re
import sys
import tomllib
import urllib.parse
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

RAG = Path(__file__).resolve().parent       # .../MovementRAG/_rag
VAULT = RAG.parent                          # .../MovementRAG
CFG = tomllib.loads((RAG / "rag_config.toml").read_text())


def load_dotenv(path: Path = VAULT / ".env"):
    """Read KEY=value lines from MovementRAG/.env into the environment (LLM_API_KEY, APP_USERNAME, APP_PASSWORD, …).

    The same file works on the Mac and on the cluster. Variables already set in the shell win, so
    `LLM_MODEL=… python3 _rag/app.py` still overrides the file for one run.
    """
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.removeprefix("export ").split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip("'\""))


load_dotenv()
# Environment overrides, e.g. LLM_BASE_URL=http://gpu-box:8000/v1 LLM_MODEL=Qwen/Qwen3-8B python3 _rag/app.py
# (lets you switch between Ollama and vLLM, or try another model, without editing the config)
for _sec in ("llm", "judge"):
    for _key in ("base_url", "model"):
        if os.environ.get(f"{_sec.upper()}_{_key.upper()}"):
            CFG[_sec][_key] = os.environ[f"{_sec.upper()}_{_key.upper()}"]

EMBED_MODELS = {"bge": "BAAI/bge-small-en-v1.5", "default": "all-MiniLM-L6-v2"}   # short names → model IDs
TOPICS = list(CFG["topics"])                # waacking, hiphop, … (the chat's topic dropdown)
EXTRAS_MARK = "\n\n───\n"          # everything after this in a chat message is UI extras, not the answer
CITATION = re.compile(r"\[(\d{1,2})\]")     # finds [1], [12] in an answer


# ------------------------------------------------------------------ ChromaDB
def embedder(name: str | None = None):
    """The function that turns text into vectors. Must be the same model used by load_chroma.py."""
    from chromadb.utils import embedding_functions
    name = name or CFG["embedding"]["model"]
    if name == "default":
        return embedding_functions.DefaultEmbeddingFunction()
    # downloads the model from Hugging Face the first time (no account needed), then runs locally
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODELS.get(name, name))


# @lru_cache makes these functions run once and reuse the result: opening the database and loading
# the embedding model are slow, so the app does it on the first question and keeps them in memory.
@lru_cache(maxsize=1)
def chroma():
    import chromadb
    return chromadb.PersistentClient(path=str(VAULT / CFG["embedding"]["db"]))


@lru_cache(maxsize=4)
def collection(name: str):
    ef = embedder()
    col = chroma().get_collection(name, embedding_function=ef)
    built = (col.metadata or {}).get("embedding_model")
    if built and built != CFG["embedding"]["model"]:
        raise SystemExit(f"collection {name!r} was built with {built!r} but [embedding].model is "
                         f"{CFG['embedding']['model']!r}; rerun load_chroma.py --reset")
    return col


# ------------------------------------------------------------------ data types
# @dataclass writes the boilerplate (__init__, __repr__) for simple "record" classes.

@dataclass
class Source:
    """One retrieved chunk, as shown to the model."""
    n: int                 # citation number shown to the model
    id: str                # chunk ID from build_chunks.py (what the question set's gold IDs refer to)
    document: str          # "Title > Section\n\nbody"
    meta: dict             # the chunk's metadata (source_file, url, topics, …)
    distance: float        # cosine distance to the question: smaller = closer in meaning

    @property
    def label(self) -> str:
        return self.document.split("\n", 1)[0]          # the "Title > Section" header line

    @property
    def link(self) -> str:
        return self.meta.get("url") or ""               # Wikipedia / profile URL; notes have none


@dataclass
class Video:
    """One CultureTube recommendation."""
    id: str
    title: str
    channel: str
    url: str               # the YouTube URL
    duration: int          # seconds
    category: str          # CultureTube taxonomy: category > subcategory > topic
    subcategory: str
    topic: str
    curated: bool          # hand-picked in CultureTube (gets a small ranking bonus)
    distance: float

    @property
    def topic_url(self) -> str:
        """Link to this topic's page on CultureTube, e.g. …/#c=Dance&s=Street+%26+Club&t=Waacking."""
        q = urllib.parse.urlencode({"c": self.category, "s": self.subcategory, "t": self.topic})
        return CFG["culturetube"]["site_url"].rstrip("#") + "#" + q

    @property
    def watch_url(self) -> str:
        """This video in CultureTube's own player (…/#c=…&t=…&v=<id>), with related videos underneath."""
        return self.topic_url + "&" + urllib.parse.urlencode({"v": self.id})

    @property
    def minutes(self) -> str:
        return f"{max(1, round(self.duration / 60))} min" if self.duration else ""


@dataclass
class Turn:
    """Everything about one question-and-answer exchange."""
    question: str                                        # what the user typed
    standalone: str                                      # the rewritten question used for search
    sources: list[Source] = field(default_factory=list)
    videos: list[Video] = field(default_factory=list)
    answer: str = ""

    @property
    def cited(self) -> list[int]:
        """Source numbers the answer actually cites (ignores invalid ones like [9] of 6)."""
        nums = {int(m) for m in CITATION.findall(self.answer)}
        return sorted(n for n in nums if 1 <= n <= len(self.sources))


# ------------------------------------------------------------------ retrieval
def topic_filter(topic: str | None) -> dict | None:
    """Chat dropdown "waacking" -> ChromaDB filter {"topic_waacking": True} (see build_chunks.topic_fields)."""
    return {f"topic_{topic}": True} if topic and topic in TOPICS else None


def retrieve(query: str, k: int | None = None, where: dict | None = None) -> list[Source]:
    """Return the k chunks closest in meaning to the query, numbered 1..k for citation."""
    r = CFG["retrieval"]
    k = k or r["k"]
    # ask for more than k (fetch_k), because some candidates get dropped below
    res = collection(CFG["build"]["collection"]).query(
        query_texts=[query], n_results=max(k, r["fetch_k"]), where=where,
        include=["documents", "metadatas", "distances"])
    out, seen = [], set()
    # Chroma returns one list per query text; we sent one query, hence the [0]
    for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
        if dist > r["max_distance"] or doc in seen:     # too far from the question, or an exact duplicate
            continue
        seen.add(doc)
        out.append(Source(len(out) + 1, cid, doc, meta, dist))
        if len(out) == k:
            break
    return out


def recommend_videos(query: str, sources: list[Source] = (), k: int | None = None) -> list[Video]:
    """Pick k CultureTube videos for this question (separate collection, never cited as evidence)."""
    c = CFG["culturetube"]
    k = k if k is not None else c["k"]
    if not k:
        return []
    try:
        col = collection(c["collection"])
    except Exception:
        return []                      # CultureTube not loaded: chat still works without it
    # Adding the titles of the top sources steers the search: for "who renamed it?" the top source
    # is "Waacking and Punking", so waacking videos win over generic results.
    hint = " ".join(s.label.split(" > ")[0] for s in sources[:2])
    res = col.query(query_texts=[f"{query} {hint}".strip()], n_results=k * 5,
                    include=["metadatas", "distances"])
    vids = []
    for m, d in zip(res["metadatas"][0], res["distances"][0]):
        if d > c["max_distance"]:
            continue
        vids.append(Video(m["id"], m["title"], m.get("channel", ""), m["url"], int(m.get("duration", 0)),
                          m["category"], m["subcategory"], m["topic"], bool(m.get("curated")), d))
    vids.sort(key=lambda v: v.distance - (0.03 if v.curated else 0))   # small nudge for hand-curated picks
    return vids[:k]


# ------------------------------------------------------------------ LLM (OpenAI-compatible: Ollama, vLLM, llama.cpp, MLX)
# Ollama and vLLM both speak the same HTTP API as OpenAI (POST /v1/chat/completions), so the
# official `openai` Python package works with either. Only base_url and model name change.

@lru_cache(maxsize=2)
def client(section: str = "llm"):
    """An API client for [llm] (the answering model) or [judge] (the grading model)."""
    from openai import OpenAI
    c = CFG[section]
    # local servers ignore the key, but the client library insists on having one
    return OpenAI(base_url=c["base_url"], api_key=os.environ.get(c["api_key_env"], "not-needed"),
                  timeout=c.get("timeout", 300))


# Qwen3 is a "hybrid thinking" model: it can write out its reasoning inside <think>…</think> before
# answering. Users should never see that text.
THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.S)


def strip_think(text: str) -> str:
    """Remove Qwen3 reasoning: finished <think>…</think> blocks and an unfinished one still streaming.

    Some newer Qwen chat templates open the <think> block inside the prompt, so the reply contains
    only the closing tag: "reasoning… </think> answer". Everything before a stray </think> is reasoning.
    """
    text = THINK_BLOCK.sub("", text)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    i = text.find("<think>")
    return (text[:i] if i != -1 else text).lstrip()


def is_ollama(section: str = "llm") -> bool:
    """Ollama's default port. Used only for its thinking switch, which vLLM would reject."""
    return ":11434" in CFG[section]["base_url"]


def _request(messages, section, stream, **over):
    """Send a chat request with the settings of [llm] or [judge]; `over` overrides temperature/max_tokens."""
    c = CFG[section]
    msgs = [dict(m) for m in messages]           # copy, so the caller's list isn't modified
    extra = {"chat_template_kwargs": {"enable_thinking": not c.get("disable_thinking", False)}}  # vLLM's switch
    if c.get("disable_thinking"):
        # "/no_think" is Qwen3's in-prompt switch; newer Qwen models ignore it, so on Ollama also send
        # reasoning_effort="none", which turns thinking off for every thinking model (and is ~3x faster)
        msgs[-1]["content"] = msgs[-1]["content"] + " /no_think"
        if is_ollama(section):
            extra["reasoning_effort"] = "none"
    args = dict(model=c["model"], messages=msgs, stream=stream,
                temperature=over.get("temperature", c["temperature"]),   # 0 = deterministic, higher = more varied
                max_tokens=over.get("max_tokens", c["max_tokens"]))      # hard cap on answer length
    if c.get("_plain_api"):                      # this server already rejected the extras once
        return client(section).chat.completions.create(**args)
    try:
        return client(section).chat.completions.create(**args, extra_body=extra)
    except Exception as e:
        # Hosted APIs (OpenRouter, Hugging Face Inference Providers, …) may refuse vLLM's
        # chat_template_kwargs with a 400. Retry without the extras and remember it for this server;
        # "/no_think" in the prompt still switches Qwen3's thinking off.
        if getattr(e, "status_code", None) != 400:
            raise
        c["_plain_api"] = True
        return client(section).chat.completions.create(**args)


def complete(messages, section: str = "llm", **over) -> str:
    """Wait for the whole answer and return it (used by the eval and the follow-up rewrite)."""
    r = _request(messages, section, stream=False, **over)
    return strip_think(r.choices[0].message.content or "")


def stream(messages, section: str = "llm", **over):
    """Yield the visible answer so far (think blocks removed) after every streamed token.

    This is a *generator* (it uses `yield`): the chat app loops over it and redraws the message each
    time, which is what makes the answer appear word by word.
    """
    full = ""
    for chunk in _request(messages, section, stream=True, **over):
        if chunk.choices and chunk.choices[0].delta.content:
            full += chunk.choices[0].delta.content
            yield strip_think(full)


# ------------------------------------------------------------------ prompting
def as_text(content) -> str:
    """Chat history content can be a str or Gradio content parts; return plain answer text.

    Everything after EXTRAS_MARK (the sources list and videos the app appends) is cut off, so the
    model only ever sees its own earlier answers, not the UI decorations.
    """
    if isinstance(content, str):
        text = content
    elif isinstance(content, dict):
        text = content.get("text") or content.get("value") or ""
    elif isinstance(content, (list, tuple)):
        text = " ".join(as_text(c) for c in content)
    else:
        text = str(content or "")
    return text.split(EXTRAS_MARK, 1)[0].strip()


def clean_history(history) -> list[dict]:
    """Normalise chat history to [{"role": "user"|"assistant", "content": "..."}] (OpenAI format)."""
    out = []
    for m in history or []:
        role = m.get("role") if isinstance(m, dict) else getattr(m, "role", None)
        content = m.get("content") if isinstance(m, dict) else getattr(m, "content", "")
        if role in ("user", "assistant"):
            text = as_text(content)
            if text:
                out.append({"role": role, "content": text})
    return out


REWRITE_PROMPT = """Rewrite the user's last message as one standalone question that can be understood
without the conversation. Resolve pronouns ("it", "she", "that style") to the names they refer to.
Keep dance terms and names exactly. If it is already standalone, return it unchanged.
Return only the question."""


def standalone_question(question: str, history: list[dict]) -> str:
    """Turn a follow-up into a self-contained search query (first questions pass through unchanged).

    Needed because search only sees the query text: "who renamed it?" alone would match nothing useful.
    """
    if not history or not CFG["retrieval"]["rewrite_followups"]:
        return question
    convo = "\n".join(f"{m['role']}: {m['content'][:600]}" for m in history[-4:])   # last 2 exchanges
    try:
        q = complete([{"role": "system", "content": REWRITE_PROMPT},
                      {"role": "user", "content": f"Conversation:\n{convo}\n\nLast message: {question}"}],
                     temperature=0.0, max_tokens=80)
        q = q.strip().strip('"').splitlines()[0].strip() if q.strip() else ""
        return q or question
    except Exception:
        return question                    # if the model is down, search with the original words


def sources_block(sources: list[Source]) -> str:
    """The text the model reads: "Sources:\n\n[1] Title > Section\n\nbody\n\n[2] …"."""
    if not sources:
        return "Sources:\n\n(no matching sources were found in the notes)"
    return "Sources:\n\n" + "\n\n".join(f"[{s.n}] {s.document}" for s in sources)


def build_messages(question: str, sources: list[Source], history: list[dict] = ()) -> list[dict]:
    """FORMAT.md layout: system prompt, earlier turns as plain text, sources only on the last user turn.

    The system prompt (in [llm]) holds the rules: use only the sources, cite as [n], start with the
    direct answer, say so when the sources don't cover it. The same layout is used for training
    data later, so a fine-tuned model sees prompts shaped exactly like the app's.
    """
    msgs = [{"role": "system", "content": CFG["llm"]["system_prompt"]}]
    msgs += list(history)
    msgs.append({"role": "user", "content": f"{sources_block(sources)}\n\nQuestion: {question}"})
    return msgs


# ------------------------------------------------------------------ end to end
def prepare(question: str, history=(), topic: str | None = None, videos: bool = True) -> Turn:
    """Steps 1–2 (+ videos): everything that happens before the model writes."""
    hist = clean_history(history)
    q = standalone_question(question, hist)
    t = Turn(question, q)
    t.sources = retrieve(q, where=topic_filter(topic))
    if videos:
        t.videos = recommend_videos(q, t.sources)
    return t


def answer(question: str, history=(), topic: str | None = None, videos: bool = True) -> Turn:
    """The whole pipeline without streaming: returns a Turn with .answer filled in (used by evaluate.py)."""
    t = prepare(question, history, topic, videos)
    t.answer = complete(build_messages(question, t.sources, clean_history(history)))
    return t


def stream_answer(t: Turn, history=()):
    """Steps 3–4 with streaming (used by app.py). Note the model sees the user's *original*
    question; the rewritten one is only for search."""
    for text in stream(build_messages(t.question, t.sources, clean_history(history))):
        t.answer = text
        yield text


def render_extras(t: Turn) -> str:
    """Markdown shown under an answer: cited sources, then CultureTube videos."""
    parts = []
    cited = set(t.cited)
    shown = [s for s in t.sources if s.n in cited] or t.sources   # if nothing was cited, show what was retrieved
    if shown:
        lines = []
        for s in shown:
            label = f"[{s.label}]({s.link})" if s.link else s.label
            where = "" if s.link else f" · `{s.meta.get('source_file', '')}`"
            # "- **[4]**", not "4.": Markdown renumbers ordered lists 1, 2, 3…, which would make the
            # list disagree with the [n] citations in the answer whenever a source isn't cited
            lines.append(f"- **[{s.n}]** {label}{where}")
        parts.append(("**Sources**" if cited else "**Retrieved (not cited)**") + "\n\n" + "\n".join(lines))
    if t.videos:
        lines = [f"- [{v.title}]({v.watch_url}) · {v.channel}{' · ' + v.minutes if v.minutes else ''} · "
                 f"more in [{v.topic}]({v.topic_url})" for v in t.videos]
        parts.append("**Watch on CultureTube**\n\n" + "\n".join(lines))
    return (EXTRAS_MARK + "\n\n".join(parts)) if parts else ""


# Running `python3 _rag/rag.py "question"` prints the sources, videos and answer: a quick debug tool.
if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Who renamed punking to waacking?"
    t = prepare(q)
    print(f"standalone: {t.standalone}\n")
    for s in t.sources:
        print(f"[{s.n}] {s.distance:.3f} {s.label}")
    for v in t.videos:
        print(f"  video {v.distance:.3f} {v.title} ({v.topic_url})")
    print("\n--- answer ---")
    for text in stream_answer(t):
        pass
    print(t.answer + render_extras(t))
