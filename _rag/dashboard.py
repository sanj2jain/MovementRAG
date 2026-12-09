#!/usr/bin/env python3
"""STEP 6: the project dashboard (Gradio). One page for everything around the chat:

  1. Index building      what is in the vector index, whether it is in sync with the notes, a chunk
                         browser, and buttons that rebuild it (build_chunks → load_chroma → audit)
  2. Method comparison   retrieval methods compared live on the test set (dense, the chat's own
                         pipeline, BM25, hybrid, topic filter), and saved evaluation runs compared
                         side by side, with a paired test (e.g. closed book vs RAG)
  3. Evidence trace      follow one question through the pipeline: every candidate chunk and why it
                         was kept or dropped, the exact prompt, the answer with its citations, and a
                         claim-by-claim groundedness check; or open any question of a saved run
  4. Automated evaluation start evaluate.py from the page, see every run, its scorecard per question
                         type, the weakest answers and the judge's calibration against human labels

    python3 _rag/dashboard.py                  # http://127.0.0.1:7861 (the chat stays on :7860)
    python3 _rag/dashboard.py --port 7900

It reuses rag.py and evaluate.py, so its numbers are the same ones the chat and the reports use.
Retrieval views need only ChromaDB; generating answers and judging need the model servers in [llm]
and [judge] (rag_config.toml). The dashboard can rebuild the index and start evaluation jobs, so it
only listens on 127.0.0.1 unless you pass --host, and --share requires APP_USERNAME/APP_PASSWORD.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime
from html import escape
from pathlib import Path

import gradio as gr

import dashboard_viz as V
from evaluate import (GROUNDEDNESS_PROMPT, QUESTIONS, agreement_stats, bootstrap_ci, judge_call,
                      load_run, paired_rows, rank_metrics)
from rag import (CFG, CITATION, RAG, TOPICS, VAULT, Source, build_messages, collection, recommend_videos,
                 sources_block, stream, topic_filter)

EVAL = RAG / "eval"
CHUNKS = VAULT / CFG["build"]["output"]
PY = sys.executable
ALL = "All topics"
K = CFG["retrieval"]["k"]


def public() -> bool:
    """True on a Hugging Face Space or a --share link. The page is read-only there: no rebuilding the
    index and no evaluation jobs, because anyone who can open it could start them."""
    return bool(os.environ.get("SPACE_ID") or os.environ.get("MOVEMENTRAG_PUBLIC"))


def judge_on() -> bool:
    """The judge defaults to Ollama on the Mac; online it needs a hosted model in JUDGE_BASE_URL."""
    return not public() or bool(os.environ.get("JUDGE_BASE_URL"))


READ_ONLY = "Read-only here: rebuilding the index and running evaluations work in the local dashboard on the Mac."


# ================================================================== shared data
_cache: dict = {}


def _cached(key: str, stamp, build):
    """Recompute build() only when stamp (usually a file's modification time) changes."""
    if _cache.get(key, (None,))[0] != stamp:
        _cache[key] = (stamp, build())
    return _cache[key][1]


def mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else 0.0


def chunks() -> list[dict]:
    return _cached("chunks", mtime(CHUNKS),
                   lambda: [json.loads(l) for l in CHUNKS.open(encoding="utf-8") if l.strip()] if CHUNKS.exists() else [])


def chunk_by_id() -> dict:
    return _cached("by_id", mtime(CHUNKS), lambda: {c["id"]: c for c in chunks()})


def questions() -> list[dict]:
    return _cached("questions", mtime(QUESTIONS),
                   lambda: [q for q in (json.loads(l) for l in QUESTIONS.open(encoding="utf-8") if l.strip())
                            if q.get("status") == "approved"])


def label_of(cid: str) -> str:
    c = chunk_by_id().get(cid)
    return c["document"].split("\n", 1)[0] if c else "(not in the current index)"


def reset_chroma():
    """Forget open ChromaDB handles after load_chroma.py rewrote the database in another process."""
    import rag
    rag.collection.cache_clear()
    rag.chroma.cache_clear()
    try:
        from chromadb.api.client import SharedSystemClient
        SharedSystemClient.clear_system_cache()
    except Exception:
        pass
    _cache.pop("methods", None)


def ping(section: str) -> tuple[bool, str]:
    """Is the OpenAI-compatible server in [llm] / [judge] answering? (GET /models, 2 s timeout)"""
    c = CFG[section]
    url = c["base_url"].rstrip("/") + "/models"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {os.environ.get(c['api_key_env'], 'x')}"})
    try:
        with urllib.request.urlopen(req, timeout=2) as r:
            return r.status == 200, c["model"]
    except Exception:
        return False, c["model"]


def status_html(chat_link: bool = True) -> str:
    llm_ok, llm = ping("llm")
    db = "ok" if (VAULT / CFG["embedding"]["db"]).exists() else "missing"
    judge = ""
    if judge_on():
        judge_ok, jm = ping("judge")
        judge = V.badge(f"judge {jm}", "good" if judge_ok else "bad") + " "
    link = (f' · chat on <a href="http://{CFG["app"]["host"]}:{CFG["app"]["port"]}" target="_blank">:{CFG["app"]["port"]}</a>'
            if chat_link else "")
    return (f'<div class="viz">{V.badge(f"answer model {llm}", "good" if llm_ok else "bad")} {judge}'
            f'{V.badge(f"ChromaDB {db}", "good" if db == "ok" else "bad")} '
            f'<span class="kv">· embedding <code>{CFG["embedding"]["model"]}</code> · k = {K} · '
            f'max distance {CFG["retrieval"]["max_distance"]}{link}</span>'
            + (f' {V.badge("read-only copy", "neutral")}' if public() else "") + "</div>")


# ------------------------------------------------------------------ evaluation runs on disk
def run_mode(name: str, meta: dict) -> str:
    if meta.get("mode"):
        return meta["mode"]
    return "closed book (no retrieval)" if name.endswith("closed-book") else "RAG"


def runs() -> list[dict]:
    """Every folder in _rag/eval/ with an eval.jsonl, newest first."""
    out = []
    if not EVAL.exists():
        return out
    for d in sorted(EVAL.iterdir(), key=lambda p: p.name, reverse=True):
        if not (d / "eval.jsonl").exists():
            continue
        meta = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}
        summ = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
        mode = run_mode(d.name, meta)
        judge = (meta.get("judge") or {}).get("model")
        out.append({"name": d.name, "path": d, "meta": meta, "summary": summ, "mode": mode,
                    "k": meta.get("k") or K, "judge": judge,
                    "label": f"{d.name}  ·  {mode}"})
    return out


def run_choices() -> list[tuple[str, str]]:
    return [(r["label"], r["name"]) for r in runs()]


def run_info(name: str) -> dict | None:
    return next((r for r in runs() if r["name"] == name), None)


def records(name: str) -> dict:
    p = EVAL / name
    return _cached(f"recs:{name}", mtime(p / "eval.jsonl"), lambda: load_run(p)[0])


def default_pair() -> tuple[str | None, str | None]:
    """The newest closed-book run and the RAG run from the same job, if there is one."""
    names = [r["name"] for r in runs()]
    for n in names:
        if n.endswith("-rag") and n[:-4] + "-closed-book" in names:
            return n[:-4] + "-closed-book", n
    rag_runs = [r["name"] for r in runs() if r["mode"].startswith("RAG")]
    return (names[1] if len(names) > 1 else None), (rag_runs[0] if rag_runs else (names[0] if names else None))


def short(name: str) -> str:
    """20261208-065137-job65426-rag → job65426-rag (labels inside charts)."""
    m = re.match(r"\d{8}-\d{6}-?(.*)", name)
    return (m.group(1) or name[:15]) if m else name


# ================================================================== 1. index building
def index_overview():
    cs = chunks()
    if not cs:
        msg = '<div class="viz-empty">No chunks yet: press “1 · Build chunks”.</div>'
        return msg, "", "", []
    metas = [c["metadata"] for c in cs]
    note_chunks = [m for m in metas if m["source_file"].startswith("notes/")]
    notes = {m["source_file"] for m in note_chunks}
    words = [m.get("word_count") or len(c["document"].split()) for c, m in zip(cs, metas)]
    kinds = Counter("notes" if m["source_file"].startswith("notes/") else
                    "Wikipedia" if m["source_file"].startswith("wikipedia") or "wikipedia" in m.get("source_kind", "")
                    else "manual records" for m in metas)

    # --- is the vector database in sync with chunks.jsonl?
    sync_rows, counts = [], {}
    try:
        col = collection(CFG["build"]["collection"])
        db_ids = set(col.get(include=[])["ids"])
        counts["movement"] = len(db_ids)
        ids = {c["id"] for c in cs}
        missing, stale = len(ids - db_ids), len(db_ids - ids)
        ok = not missing and not stale
        sync_rows.append(V.badge("index matches chunks.jsonl" if ok else
                                 f"{missing} chunks not loaded, {stale} stale in ChromaDB: run “2 · Sync ChromaDB”",
                                 "good" if ok else "warn"))
    except Exception as e:
        sync_rows.append(V.badge(f"ChromaDB not readable: {type(e).__name__}", "bad"))
    try:
        counts["culturetube"] = collection(CFG["culturetube"]["collection"]).count()
    except Exception:
        counts["culturetube"] = None
    if not (VAULT / "notes").exists():
        changed = None                          # online copy: the notes themselves aren't uploaded
    else:
        changed = [p for p in [*(VAULT / "notes").rglob("*.md"), *(RAG / "manual").glob("*.jsonl")]
                   if mtime(p) > mtime(CHUNKS) + 2]
    if changed is None:
        pass
    elif changed:
        newest = max(changed, key=mtime).relative_to(VAULT)
        sync_rows.append(V.badge(f"{len(changed)} note(s) or manual file(s) changed since the last build "
                                 f"(latest: {newest}): rebuild", "warn"))
    else:
        sync_rows.append(V.badge("chunks.jsonl is newer than every note and manual record", "good"))
    built = datetime.fromtimestamp(mtime(CHUNKS)).strftime("%Y-%m-%d %H:%M")

    tiles = V.tiles([
        ("Notes", len(notes), f"{len({n.split('/')[1] for n in notes})} topic folders"),
        ("Chunks", f"{len(cs):,}", f"{kinds['notes']:,} notes · {kinds['Wikipedia']} Wikipedia · {kinds['manual records']} manual"),
        ("Words per chunk", f"{sum(words) / len(words):.0f}", f"median {sorted(words)[len(words) // 2]}, limit {CFG['build']['max_words']}"),
        ("movement collection", f"{counts.get('movement', 0):,}" if counts.get("movement") is not None else "–", "vectors in ChromaDB"),
        ("culturetube collection", f"{counts['culturetube']:,}" if counts.get("culturetube") else "–", "videos for recommendations"),
        ("Embedding model", CFG["embedding"]["model"], f"chunks built {built}"),
    ]) + '<div class="viz">' + " ".join(sync_rows) + "</div>"

    # --- composition charts
    dt = Counter(m["doc_type"] for m in metas).most_common()
    tp = Counter(m.get("primary_topic") or "(none)" for m in metas).most_common()
    edges = list(range(0, 300, 25))
    bins = Counter(min(w // 25, len(edges) - 1) for w in words)
    hist_labels = [f"{e}–{e + 24}" if e < edges[-1] else f"{e}+" for e in edges]
    charts = (
        '<div class="cols">' +
        V.card("Chunks by document type", V.hbars([d for d, _ in dt], [n for _, n in dt], label_w=100, width=420),
               "topic = a section of a topic note · reference = lists and glossaries · pioneer_row = one row of "
               "the pioneers table · person / person_profile = notes and profiles about people") +
        V.card("Chunks by primary topic", V.hbars([t for t, _ in tp], [n for _, n in tp], label_w=100, width=420),
               "A chunk can belong to several topics; this counts only its first (primary) one.") +
        "</div>" +
        V.card("Chunk length (words)", V.histogram(hist_labels, [bins.get(i, 0) for i in range(len(edges))]),
               f"Note sections under {CFG['build']['min_words']} words are merged into the next one and longer ones "
               f"are split at {CFG['build']['max_words']} words. The short chunks are mostly pioneer-table rows and "
               "profiles, which are one record each by design.")
    )

    # --- per-note table: size and test-set coverage
    gold_by_file = Counter(f for q in questions() for f in set(q.get("source_files") or []))
    per = defaultdict(lambda: [0, 0, 0])            # chunks, words, tiny
    for m, w in zip(metas, words):
        if m["source_file"].startswith("notes/"):
            p = per[m["source_file"]]
            p[0] += 1
            p[1] += w
            p[2] += w < 25
    note_rows = sorted(([f.split("/")[1], Path(f).stem, n, w, round(w / n), t, gold_by_file.get(f, 0)]
                        for f, (n, w, t) in per.items()), key=lambda r: (-r[2], r[1]))
    uncovered = sum(1 for r in note_rows if r[6] == 0)
    note_md = (f"**{len(note_rows)} notes.** {uncovered} of them have no test question yet "
               "(`questions` = 0): good candidates when growing the test set.")
    return tiles, charts, note_md, note_rows


def chunk_search(text: str, doc_type: str, topic: str):
    text = (text or "").strip().lower()
    rows = []
    for c in chunks():
        m = c["metadata"]
        if doc_type not in (None, "All") and m["doc_type"] != doc_type:
            continue
        if topic not in (None, ALL) and not m.get(f"topic_{topic}"):
            continue
        if text and text not in c["id"].lower() and text not in c["document"].lower():
            continue
        rows.append([c["id"], c["document"].split("\n", 1)[0], m["doc_type"], m.get("word_count"), m["source_file"]])
        if len(rows) >= 300:
            break
    return rows


def chunk_detail(cid: str) -> str:
    c = chunk_by_id().get((cid or "").strip())
    if not c:
        return '<div class="viz-empty">Pick a row above or paste a chunk ID.</div>' if not cid else \
            f'<div class="viz-empty">No chunk with ID <code>{escape(cid)}</code> in the current index.</div>'
    meta = {k: v for k, v in c["metadata"].items() if not (k.startswith("topic_") and v is False)}
    return (f'<div class="viz src"><div class="viz-title">{V.esc(c["document"].split(chr(10), 1)[0])}</div>'
            f'<div class="mono kv">{V.esc(c["id"])}</div><pre>{V.esc(c["document"])}</pre>'
            f'<pre class="mono kv">{V.esc(json.dumps(meta, indent=1, ensure_ascii=False))}</pre></div>')


# ------------------------------------------------------------------ running the pipeline scripts
def run_stream(*cmds: list[str]):
    """Run commands one after another in the repo root and yield the growing log (for a gr.Code box).

    Progress lines that end in a carriage return ("  12/100 q012") replace each other instead of
    piling up. Cancelling the event in the page (Stop button) terminates the running process.
    """
    if public():
        yield READ_ONLY
        return
    log: list[str] = []
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    for cmd in cmds:
        log.append("$ " + " ".join(c if " " not in c else f"'{c}'" for c in cmd[1:]))
        yield "\n".join(log)
        proc = subprocess.Popen([PY] + cmd[1:] if cmd[0] == "python3" else cmd, cwd=VAULT, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            prog = False
            for line in proc.stdout:            # text mode: "\r" also ends a line
                line = line.rstrip("\n")
                is_prog = bool(re.match(r"^\s+\d+/\d+\s", line))
                if is_prog and prog:
                    log[-1] = line
                elif line.strip():
                    log.append(line)
                prog = is_prog
                yield "\n".join(log[-400:])
            proc.wait()
        finally:
            if proc.poll() is None:
                proc.terminate()
        log.append(f"→ exit code {proc.returncode}\n")
        yield "\n".join(log[-400:])
        if proc.returncode:
            log.append("Stopped: the step above failed.")
            yield "\n".join(log[-400:])
            return
    reset_chroma()


# ================================================================== 2. method comparison
STOP = set("a an the of and or in on to for is are was were what who how why which does do did with as by "
           "from that this it its be at into about between their his her they them can could would should "
           "one some there these those has have had not no than then so".split())


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1]


class BM25:
    """Okapi BM25, the classic keyword-search ranking (k1 = 1.5, b = 0.75), over chunks.jsonl."""

    def __init__(self, docs: list[tuple[str, str]], k1: float = 1.5, b: float = 0.75):
        self.ids = [i for i, _ in docs]
        toks = [tokens(t) for _, t in docs]
        self.len = [len(t) for t in toks]
        self.avg = sum(self.len) / max(1, len(self.len))
        self.post: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for d, t in enumerate(toks):
            for w, n in Counter(t).items():
                self.post[w].append((d, n))
        self.N, self.k1, self.b = len(docs), k1, b

    def search(self, query: str, n: int = 50) -> list[str]:
        score: dict[int, float] = defaultdict(float)
        for w in set(tokens(query)):
            plist = self.post.get(w, [])
            if not plist:
                continue
            idf = math.log(1 + (self.N - len(plist) + 0.5) / (len(plist) + 0.5))
            for d, tf in plist:
                score[d] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.len[d] / self.avg))
        return [self.ids[d] for d, _ in sorted(score.items(), key=lambda x: -x[1])[:n]]


def rrf(*lists: list[str], c: int = 60, n: int = 50) -> list[str]:
    """Reciprocal rank fusion: score = Σ 1 / (60 + rank) over the input rankings."""
    s: dict[str, float] = defaultdict(float)
    for lst in lists:
        for r, cid in enumerate(lst, 1):
            s[cid] += 1 / (c + r)
    return [cid for cid, _ in sorted(s.items(), key=lambda x: -x[1])[:n]]


METHODS = {
    "Dense (bge-small)": "the raw nearest-neighbour ranking from ChromaDB; what evaluate.py scores",
    "Chat pipeline": f"dense + the chat's own clean-up: drop hits beyond max_distance "
                     f"{CFG['retrieval']['max_distance']} and duplicate texts (rag.retrieve)",
    "BM25 (keywords)": "classic keyword search over the same chunks, no embeddings",
    "Hybrid (dense + BM25)": "reciprocal rank fusion of the dense and BM25 rankings",
    "Dense + topic filter": "dense, limited to the question's first listed topic, as if the user had picked "
                            "it in the chat's topic filter; gold chunks tagged with another topic are then out of reach",
}
KS = list(range(1, 21))


def method_rankings() -> tuple[list[dict], dict]:
    """Rank the answerable test questions with every method (top 50); cached until the index changes."""
    def build():
        qs = [q for q in questions() if q.get("answerable") and q.get("source_chunk_ids")]
        col = collection(CFG["build"]["collection"])
        res = col.query(query_texts=[q["question"] for q in qs], n_results=50,
                        include=["documents", "distances"])
        bm = BM25([(c["id"], c["document"]) for c in chunks()])
        maxd = CFG["retrieval"]["max_distance"]
        out = {m: {} for m in METHODS}
        for i, q in enumerate(qs):
            dense = res["ids"][i]
            out["Dense (bge-small)"][q["id"]] = dense
            seen, chat = set(), []
            for cid, doc, d in zip(res["ids"][i], res["documents"][i], res["distances"][i]):
                if d <= maxd and doc not in seen:
                    seen.add(doc)
                    chat.append(cid)
            out["Chat pipeline"][q["id"]] = chat
            kw = bm.search(q["question"])
            out["BM25 (keywords)"][q["id"]] = kw
            out["Hybrid (dense + BM25)"][q["id"]] = rrf(dense, kw)
            topic = next((t for t in (q.get("topics") or []) if t in TOPICS), None)
            if topic:
                r = col.query(query_texts=[q["question"]], n_results=50, where=topic_filter(topic), include=[])
                out["Dense + topic filter"][q["id"]] = r["ids"][0]
            else:
                out["Dense + topic filter"][q["id"]] = dense
        return qs, out
    return _cached("methods", (mtime(CHUNKS), mtime(VAULT / CFG["embedding"]["db"] / "chroma.sqlite3"),
                               mtime(QUESTIONS)), build)


def method_comparison(metric: str, k: int):
    k = int(k)
    qs, ranks = method_rankings()
    key = {"recall": "recall@{k}", "hit": "hit@{k}", "ndcg": "ndcg@{k}"}[metric]

    def scores(method, kk):
        return [rank_metrics(ranks[method][q["id"]][:20], q["source_chunk_ids"], kk) for q in qs]

    curve = [{"name": m, "values": [round(sum(s[key.format(k=kk)] for s in scores(m, kk)) / len(qs), 3) for kk in KS]}
             for m in METHODS]
    title = {"recall": "Recall@k: share of gold chunks found in the top k",
             "hit": "Hit@k: questions with at least one gold chunk in the top k",
             "ndcg": "nDCG@k: like recall, but finds near the top count more"}[metric]
    chart = V.card(title, V.lines(KS, curve, marker_x=k, marker_label=f"k = {k}", x_label="k (chunks given to the model)"),
                   f"{len(qs)} answerable test questions with gold chunk IDs. The chat sends the model k = {K} chunks.")
    rows = []
    for m, desc in METHODS.items():
        sc = scores(m, k)
        cells = [m]
        for name in (f"hit@{k}", f"recall@{k}", "mrr", f"ndcg@{k}"):
            xs = [s[name] for s in sc]
            ci = bootstrap_ci(xs)
            cells.append(f"<b>{sum(xs) / len(xs):.3f}</b> <span class='kv'>[{ci[0]:.2f}, {ci[1]:.2f}]</span>")
        cells.append(f"<span class='kv'>{V.esc(desc)}</span>")
        rows.append(cells)
    tbl = V.card(f"All methods at k = {k} (mean and 95% bootstrap CI)",
                 V.table(["method", f"hit@{k}", f"recall@{k}", "MRR (top 20)", f"nDCG@{k}", "what it is"], rows))
    types = sorted({q["question_type"] for q in qs})
    vals, ns = [], []
    for m in METHODS:
        sc = dict(zip([q["id"] for q in qs], scores(m, k)))
        r, n = [], []
        for t in types:
            xs = [sc[q["id"]][key.format(k=k)] for q in qs if q["question_type"] == t]
            r.append(sum(xs) / len(xs) if xs else None)
            n.append(len(xs))
        vals.append(r)
        ns.append(n)
    heat = V.card(f"{key.format(k=k)} by question type", V.heat_table(list(METHODS), types, vals, ns=ns),
                  "Darker = better. Small groups (how_to, synthesis, person) have wide uncertainty.")
    return chart + tbl + heat


# ------------------------------------------------------------------ saved runs, side by side
def run_metrics(k: int) -> list[str]:
    return [f"recall@{k}", "mrr", "citations_valid", "cites_when_expected", "keypoint_recall",
            "faithfulness", "behavior_correct"]


NICE = {"keypoint_recall": "key points", "faithfulness": "faithful", "behavior_correct": "behaviour",
        "citations_valid": "valid cites", "cites_when_expected": "cites", "mrr": "MRR",
        "declined": "declined", "latency_s": "latency (s)"}


def nice(m: str) -> str:
    return NICE.get(m, m)


def runs_comparison(names: list[str], type_metric: str):
    names = [n for n in (names or []) if run_info(n)][:4]
    if not names:
        return '<div class="viz-empty">Pick one to four runs.</div>'
    infos = [run_info(n) for n in names]
    k = infos[0]["k"]
    ms = run_metrics(k)
    series = []
    for r in infos:
        a = r["summary"].get("ALL", {})
        series.append({"name": short(r["name"]), "values": [a.get(m) for m in ms], "ci": [a.get(f"{m}_ci") for m in ms]})
    chart = V.card("Headline metrics (higher is better; whiskers = 95% CI)",
                   V.grouped_bars([nice(m) for m in ms], series),
                   "Retrieval metrics are the same for every run on the same index; closed-book runs have no "
                   "citations. Retrieval-only runs show retrieval metrics only.")
    lat = [r["summary"].get("ALL", {}).get("latency_s") for r in infos]
    lat_chart = V.card("Latency per answer (seconds, lower is better)",
                       V.hbars([short(n) for n in names], [x or 0 for x in lat], digits=2,
                               colors=[V.SERIES[i] for i in range(len(names))], label_w=150, width=420))
    rows = []
    for r in infos:
        a = r["summary"].get("ALL", {})
        rows.append([f"<b>{V.esc(short(r['name']))}</b>", V.esc(r["mode"]), V.esc(r["meta"].get("model", "?")),
                     V.esc(r["judge"] or "–"), a.get("n", "")] +
                    [(f"{a[m]:.3f}<br><span class='kv'>[{a[m + '_ci'][0]}, {a[m + '_ci'][1]}] n={a.get(m + '_n')}</span>"
                      if a.get(m) is not None and a.get(m + "_ci") else V.fmt(a.get(m), 3)) for m in ms + ["latency_s"]])
    tbl = V.card("Table view", V.table(["run", "mode", "model", "judge", "n"] + [nice(m) for m in ms + ["latency_s"]], rows))
    m = type_metric.replace("@K", f"@{k}")
    types = sorted({t for r in infos for t in r["summary"] if t != "ALL"})
    tser = [{"name": short(r["name"]), "values": [r["summary"].get(t, {}).get(m) for t in types],
             "ci": [r["summary"].get(t, {}).get(f"{m}_ci") for t in types]} for r in infos]
    by_type = V.card(f"{nice(m)} by question type", V.grouped_bars(types, tser),
                     "Groups with few questions (how_to 2, synthesis 6, person 8) have wide intervals.")
    return '<div class="cols">' + chart + lat_chart + "</div>" + tbl + by_type


def paired(a: str, b: str):
    if not a or not b or a == b:
        return '<div class="viz-empty">Pick two different runs.</div>'
    A, B = records(a), records(b)
    if not set(A) & set(B):
        return '<div class="viz-empty">The two runs have no questions in common.</div>'
    k = (run_info(b) or {}).get("k") or K
    rows = paired_rows(A, B, k)
    lower_better = {"declined", "latency_s"}
    frows, trows = [], []
    for m, n, ma, mb, d, ci, better, worse, tied, p in rows:
        lo, hi = (json.loads(ci) if ci else (None, None))
        if m != "latency_s":
            frows.append({"label": nice(m), "d": d, "lo": lo, "hi": hi,
                          "note": "(lower is better)" if m in lower_better else ""})
        sig = lo is not None and (lo > 0 or hi < 0)
        good = sig and ((d > 0) != (m in lower_better))
        verdict = (V.badge("B better", "good") if good else V.badge("B worse", "bad")) if sig else V.badge("no clear difference")
        trows.append([nice(m), n, V.fmt(ma, 3), V.fmt(mb, 3), f"<b>{d:+.3f}</b>", ci, better, worse, tied,
                      V.fmt(p, 4), verdict])
    head = (f'<div class="viz kv">A = <code>{V.esc(a)}</code> ({V.esc(run_info(a)["mode"])}) · '
            f'B = <code>{V.esc(b)}</code> ({V.esc(run_info(b)["mode"])}) · '
            f'{len(set(A) & set(B))} questions in both</div>')
    plot = V.card("Δ = B − A per metric, with 95% paired bootstrap CI", V.forest(frows),
                  "A CI that does not cross 0 means the difference is unlikely to come from a few lucky questions. "
                  "Pairing on the same questions removes question difficulty from the comparison.")
    tbl = V.card("Paired comparison (same numbers as evaluate.py --compare)",
                 V.table(["metric", "n", "A", "B", "Δ", "95% CI of Δ", "B better", "B worse", "tied", "sign-test p", ""], trows))
    # the questions that changed most
    diffs = []
    for qid in sorted(set(A) & set(B)):
        x, y = A[qid].get("keypoint_recall"), B[qid].get("keypoint_recall")
        if x is not None and y is not None and abs(y - x) > 1e-9:
            diffs.append((y - x, qid, A[qid]["question_type"], A[qid]["question"], x, y))
    diffs.sort()
    show = diffs[:5] + [d for d in diffs[-5:] if d not in diffs[:5]]
    qrows = [[V.esc(qid), V.esc(t), V.esc(q[:90]), V.fmt(x), V.fmt(y), f"<b>{d:+.2f}</b>"] for d, qid, t, q, x, y in show]
    qt = V.card("Questions whose key-point recall changed most (open them in Evidence trace)",
                V.table(["id", "type", "question", "A", "B", "Δ"], qrows)) if qrows else ""
    return head + plot + tbl + qt


# ================================================================== 3. evidence trace
def cite_html(answer: str, n_sources: int) -> str:
    """The answer as HTML with each [n] turned into a chip; invalid numbers are flagged."""
    h = escape(answer or "").replace("\n", "<br>")
    h = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", h)

    def chip(m):
        n = int(m.group(1))
        if 1 <= n <= n_sources:
            return f'<span class="cite" title="source [{n}]">[{n}]</span>'
        return f'<span class="cite cite-bad" title="no source [{n}] was given to the model">[{n}] ✗</span>'
    return f'<div class="answer">{CITATION.sub(chip, h) or "<span class=kv>(no answer)</span>"}</div>'


def sources_html(srcs: list[dict], cited: set[int]) -> str:
    out = []
    for s in srcs:
        is_c = s["n"] in cited
        tags = V.badge("cited", "good") if is_c else V.badge("not cited")
        link = f' · <a href="{V.esc(s["url"])}" target="_blank">link</a>' if s.get("url") else ""
        out.append(f'<details class="src{" cited" if is_c else ""}"><summary>'
                   f'<b>[{s["n"]}]</b> {V.esc(s["label"])} <span class="kv">· distance {s["distance"]:.3f}{link}</span> '
                   f'{tags}<div class="mono kv">{V.esc(s["id"])} · {V.esc(s["source_file"])}</div></summary>'
                   f'<pre>{V.esc(s["document"])}</pre></details>')
    return '<div class="viz">' + "".join(out) + "</div>"


def trace_retrieval(question: str, topic: str, k: int, maxd: float):
    """Retrieval exactly as rag.retrieve does it, but keeping every candidate and the reason for its fate."""
    question = (question or "").strip()
    if not question:
        empty = '<div class="viz-empty">Type a question or pick a test question.</div>'
        return empty, "", "", "", "", {}
    k, maxd = int(k), float(maxd)
    topic = None if topic in (None, ALL) else topic
    r = CFG["retrieval"]
    res = collection(CFG["build"]["collection"]).query(
        query_texts=[question], n_results=max(k, r["fetch_k"]), where=topic_filter(topic),
        include=["documents", "metadatas", "distances"])
    cands, kept, seen = [], [], set()
    for rank, (cid, doc, meta, dist) in enumerate(zip(res["ids"][0], res["documents"][0],
                                                      res["metadatas"][0], res["distances"][0]), 1):
        if dist > maxd:
            fate = "dropped: beyond max distance"
        elif doc in seen:
            fate = "dropped: duplicate text"
        elif len(kept) >= k:
            fate = "not sent: beyond k"
        else:
            seen.add(doc)
            kept.append({"n": len(kept) + 1, "id": cid, "document": doc, "label": doc.split("\n", 1)[0],
                         "distance": dist, "url": meta.get("url", ""), "source_file": meta.get("source_file", "")})
            fate = f"source [{len(kept)}]"
        cands.append((rank, cid, doc.split("\n", 1)[0], dist, fate, meta.get("source_file", "")))

    n_cut = sum(1 for c in cands if c[4] == "dropped: beyond max distance")
    n_dup = sum(1 for c in cands if c[4] == "dropped: duplicate text")
    steps = [("question", "1", "single turn: no rewrite"),
             ("candidates", len(cands), f"fetch_k = {r['fetch_k']}" + (f", topic {topic}" if topic else "")),
             ("too far", n_cut, f"distance > {maxd}"), ("duplicates", n_dup, "same text"),
             ("sources", len(kept), f"k = {k}")]
    pipe = '<div class="viz pipeline">' + '<span class="arrow">→</span>'.join(
        f'<div class="step"><span>{V.esc(a)}</span><b>{V.esc(b)}</b><span>{V.esc(c)}</span></div>' for a, b, c in steps) + "</div>"

    colors = ["var(--s1)" if c[4].startswith("source") else "var(--muted-bar)" for c in cands]
    labels = [f"#{c[0]} {c[2].split(' > ')[0]}" for c in cands]
    chart = V.card("Cosine distance of every candidate (shorter = closer in meaning)",
                   V.hbars(labels, [round(c[3], 3) for c in cands], digits=3, colors=colors,
                           marker=maxd, marker_label=f"max distance {maxd}", vmax=max([maxd] + [c[3] for c in cands]) * 1.05,
                           tips=[f"#{c[0]} {c[2]}: {c[3]:.3f} → {c[4]}" for c in cands], label_w=220),
                   "Blue = sent to the model as a numbered source; grey = dropped or beyond k.")
    rows = [[c[0], (V.badge(c[4], "good") if c[4].startswith("source") else V.badge(c[4], "warn" if "dropped" in c[4] else "neutral")),
             f"{c[3]:.3f}", V.esc(c[2]),
             f'<span class="mono">{V.esc(c[1])}</span>'] for c in cands]
    table = V.card("Every candidate and what happened to it", V.table(["rank", "fate", "distance", "chunk", "id"], rows))
    srcs = [Source(s["n"], s["id"], s["document"], {"source_file": s["source_file"], "url": s["url"]}, s["distance"]) for s in kept]
    prompt = "\n\n".join(f"── {m['role']} ──\n{m['content']}" for m in build_messages(question, srcs))
    state = {"question": question, "sources": kept, "answer": ""}
    return pipe, chart + table, prompt, sources_html(kept, set()), "", state


def trace_answer(state: dict):
    """Stream the model's answer to the traced sources; then mark which sources it cited."""
    if not state or not state.get("question"):
        yield '<div class="viz-empty">Trace a question first.</div>', gr.update(), state
        return
    srcs = [Source(s["n"], s["id"], s["document"], {"source_file": s["source_file"], "url": s["url"]}, s["distance"])
            for s in state["sources"]]
    text = ""
    try:
        for text in stream(build_messages(state["question"], srcs)):
            yield cite_html(text, len(srcs)), gr.update(), state
    except Exception as e:
        c = CFG["llm"]
        yield (f'<div class="viz">{V.badge(f"model server not reachable at {c["base_url"]} ({type(e).__name__})", "bad")}'
               f'<p class="kv">Start Ollama (<code>ollama serve</code>) or vLLM, or check [llm] in rag_config.toml.</p></div>'), gr.update(), state
        return
    state = {**state, "answer": text}
    cited = {int(n) for n in CITATION.findall(text) if 1 <= int(n) <= len(srcs)}
    bad = sorted({int(n) for n in CITATION.findall(text)} - cited)
    note = (f'<div class="viz">{V.badge(f"cites {len(cited)} of {len(srcs)} sources", "good" if cited else "warn")} '
            + (V.badge(f"invalid citation numbers {bad}", "bad") if bad else V.badge("all citation numbers valid", "good"))
            + "</div>")
    vids = recommend_videos(state["question"], srcs)
    vhtml = ("<div class='viz kv'>CultureTube picks: " + " · ".join(
        f'<a href="{V.esc(v.watch_url)}" target="_blank">{V.esc(v.title)}</a> ({v.distance:.2f})' for v in vids) + "</div>") if vids else ""
    yield cite_html(text, len(srcs)) + note + vhtml, sources_html(state["sources"], cited), state


def trace_ground(state: dict):
    """Ask the judge model to split the answer into claims and check each against the sources."""
    if not judge_on():
        return '<div class="viz-empty">No judge model is set for this online copy (JUDGE_BASE_URL).</div>'
    if not state or not state.get("answer"):
        return '<div class="viz-empty">Generate an answer first.</div>'
    srcs = [Source(s["n"], s["id"], s["document"], {}, s["distance"]) for s in state["sources"]]
    try:
        g = judge_call(GROUNDEDNESS_PROMPT, f"{sources_block(srcs)}\n\nMODEL ANSWER:\n{state['answer']}")
    except Exception as e:
        return f'<div class="viz">{V.badge(f"judge not reachable at {CFG["judge"]["base_url"]} ({type(e).__name__})", "bad")}</div>'
    if not g:
        return f'<div class="viz">{V.badge("the judge did not return readable JSON", "bad")}</div>'
    claims = g.get("claims", [])
    ok = sum(bool(c.get("supported")) for c in claims)
    rows = [[V.badge("supported", "good") if c.get("supported") else V.badge("unsupported", "bad"),
             cite_html(str(c.get("claim", "")), len(srcs)).replace('class="answer"', "")] for c in claims]
    return (V.tiles([("Faithfulness", f"{ok / len(claims):.2f}" if claims else "1.00", f"{ok} of {len(claims)} claims supported"),
                     ("Judge", CFG["judge"]["model"], "groundedness prompt from evaluate.py")]) +
            V.table(["verdict", "claim"], rows))


# ------------------------------------------------------------------ a saved evaluation record
FILTERS = {
    "All questions": lambda r, k: True,
    "Retrieval misses (no gold chunk in top k)": lambda r, k: r.get(f"hit@{k}") == 0.0,
    "Wrong behaviour (judge)": lambda r, k: r.get("behavior_correct") is False,
    "Has unsupported claims": lambda r, k: bool(r.get("unsupported")),
    "Key-point recall below 0.5": lambda r, k: r.get("keypoint_recall") is not None and r["keypoint_recall"] < 0.5,
    "Unanswerable questions": lambda r, k: r.get("question_type") == "unanswerable",
    "Errors": lambda r, k: bool(r.get("error") or r.get("judge_error")),
}


def record_choices(run: str, filt: str):
    if not run:
        return gr.update(choices=[], value=None)
    k = (run_info(run) or {}).get("k") or K
    recs = [r for r in records(run).values() if FILTERS[filt](r, k)]
    ch = [(f"{r['id']} · {r['question_type']} · {r['question'][:80]}", r["id"]) for r in sorted(recs, key=lambda r: r["id"])]
    return gr.update(choices=ch, value=ch[0][1] if ch else None)


def score_tiles(r: dict, k: int) -> str:
    items = []
    for m, lab in ((f"recall@{k}", f"recall@{k}"), ("mrr", "MRR"), ("keypoint_recall", "key-point recall"),
                   ("faithfulness", "faithfulness"), ("behavior_correct", "behaviour"), ("latency_s", "latency (s)")):
        v = r.get(m)
        if v is None:
            continue
        items.append((lab, ("✓ right" if v else "✗ wrong") if isinstance(v, bool) else V.fmt(float(v)), ""))
    return V.tiles(items)


def answer_block(r: dict, k: int, title: str) -> str:
    if not r:
        return ""
    got = r.get("retrieved_ids") or []
    out = [f'<div class="viz-title">{V.esc(title)}</div>', score_tiles(r, k)]
    if r.get("error"):
        out.append(V.badge(f"error: {r['error']}", "bad"))
    if r.get("model_answer") is not None:
        out.append(cite_html(r["model_answer"], len(got) or 99))
    if r.get("behavior"):
        out.append(f'<div class="viz kv">judge: behaviour <b>{V.esc(r["behavior"])}</b> · {V.esc(r.get("judge_notes", ""))}</div>')
    kps = r.get("key_points_judged") or []
    if kps:
        out.append(V.table(["key point", ""], [[V.esc(x.get("point")), V.badge("covered", "good") if x.get("covered") else V.badge("missing", "bad")] for x in kps]))
    cl = r.get("claims") or []
    if cl:
        out.append(V.table(["claim in the answer", "judge"], [[cite_html(str(x.get("claim")), 99).replace('class="answer"', ""),
                                                               V.badge("supported", "good") if x.get("supported") else V.badge("unsupported", "bad")] for x in cl]))
    return '<div class="viz">' + "".join(out) + "</div>"


def record_view(run: str, qid: str, other: str):
    if not run or not qid:
        return '<div class="viz-empty">Pick a run and a question.</div>'
    r = records(run).get(qid)
    if not r:
        return '<div class="viz-empty">Not in this run.</div>'
    info = run_info(run)
    k = info["k"]
    head = (f'<div class="viz"><div class="viz-title">{V.esc(r["id"])} · {V.esc(r["question"])}</div>'
            f'<div class="kv">{V.esc(r["question_type"])} · {V.esc(r.get("difficulty", ""))} · '
            f'{"answerable" if r.get("answerable") else "not answerable from the notes"} · topics {V.esc(", ".join(r.get("topics") or []))} · '
            f'closest distance {V.fmt(r.get("top_distance"), 3)}</div></div>')
    # retrieval: the ranked list and which sources were cited
    ranked = r.get("retrieved_ids") or r.get("ranked_ids") or []
    cited = set(r.get("citations") or [])
    rows = []
    for i, cid in enumerate(ranked, 1):
        rows.append([i, V.esc(label_of(cid)), V.badge("cited", "good") if i in cited else "",
                     f'<span class="mono">{V.esc(cid)}</span>'])
    ret = V.card(f"Retrieved for the model (top {len(ranked)})",
                 V.table(["[n]", "chunk", "", "id"], rows),
                 "Chunk titles come from the current index; if notes changed since this run, IDs may no longer match.")
    main = answer_block(r, k, f"{short(run)} ({info['mode']})")
    side = ""
    if other and other != run:
        o = records(other).get(qid)
        side = answer_block(o, (run_info(other) or {}).get("k") or K, f"{short(other)} ({run_info(other)['mode']})") if o else \
            '<div class="viz-empty">This question is not in the comparison run.</div>'
    body = f'<div class="cols"><div>{main}</div><div>{side}</div></div>' if side else main
    ref = (f'<details class="src"><summary><b>Reference answer and key points</b></summary><pre>{V.esc(r.get("reference_answer", ""))}'
           f'\n\nKey points:\n' + "\n".join(f"- {V.esc(x)}" for x in r.get("key_points") or []) + "</pre></details>")
    return head + body + ret + ref


# ================================================================== 4. automated evaluation
MODES = {
    "Retrieval only (no model needed, ~1 min)": [["--retrieval-only"]],
    "RAG, rule-based checks (answer model, no judge)": [["--no-judge"]],
    "RAG + LLM judge (full scorecard)": [[]],
    "Closed book + LLM judge (baseline)": [["--no-retrieval"]],
    "RAG vs closed book, paired (both runs + comparison)": [["--no-retrieval"], []],
}


def start_eval(mode: str, limit, types: list[str], workers, human, k):
    if public():
        yield READ_ONLY
        return
    needs = [] if mode.startswith("Retrieval") else (["llm"] if "no judge" in mode else ["llm", "judge"])
    for sec in needs:
        ok, model = ping(sec)
        if not ok:
            yield (f"The [{sec}] server at {CFG[sec]['base_url']} (model {model}) is not answering.\n"
                   "Start it (Ollama: `ollama serve`; vLLM: _rag/serve_vllm.sh) or pick “Retrieval only”.")
            return
    common = ["--k", str(int(k)), "--workers", str(int(workers))]
    if limit:
        common += ["--limit", str(int(limit))]
    if types:
        common += ["--types", ",".join(types)]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + "-dash"
    cmds, outs = [], []
    for i, extra in enumerate(MODES[mode]):
        suffix = "" if len(MODES[mode]) == 1 else ("-closed-book" if "--no-retrieval" in extra else "-rag")
        out = f"_rag/eval/{stamp}{suffix}"
        outs.append(out)
        hs = ["--human-sample", str(int(human))] if human and "--retrieval-only" not in extra else []
        cmds.append(["python3", "_rag/evaluate.py", *extra, *common, *hs, "--out", out])
    if len(outs) == 2:
        cmds.append(["python3", "_rag/evaluate.py", "--compare", outs[0], outs[1]])
    yield from run_stream(*cmds)


def history_html():
    rs = runs()
    if not rs:
        return '<div class="viz-empty">No evaluation runs yet in _rag/eval/.</div>'
    rows = []
    for r in rs:
        a = r["summary"].get("ALL", {})
        k = r["k"]
        rows.append([f'<span class="mono" title="{V.esc(r["name"])}">{V.esc(r["name"][:15])}<br>{V.esc(short(r["name"]))}</span>', V.esc(r["mode"]), V.esc(r["meta"].get("model", "?")),
                     V.esc(r["judge"] or "–"), a.get("n", "")] +
                    [V.fmt(a.get(m), 3) for m in (f"recall@{k}", "mrr", "citations_valid", "keypoint_recall",
                                                  "faithfulness", "behavior_correct", "latency_s")])
    tbl = V.card(f"All runs ({len(rs)})", V.table(["run", "mode", "model", "judge", "n", "recall@k", "MRR", "valid cites",
                                                   "key points", "faithful", "behaviour", "latency"], rows))
    full = len(questions())
    judged = [r for r in reversed(rs) if r["mode"] == "RAG" and r["summary"].get("ALL", {}).get("n") == full
              and r["summary"]["ALL"].get("keypoint_recall") is not None]
    trend = ""
    if len(judged) >= 2:
        ser = [{"name": nice(m), "values": [r["summary"]["ALL"].get(m) for r in judged]}
               for m in ("keypoint_recall", "faithfulness", "behavior_correct")]
        trend = V.card(f"RAG runs with the judge on all {full} questions, oldest → newest",
                       V.lines([short(r["name"]) for r in judged], ser),
                       "Smaller runs (--limit, --types) are left out so the points are comparable. A change to "
                       "prompts, k or notes should keep every line level or rising.")
    return trend + tbl


def report_html(run: str):
    info = run_info(run) if run else None
    if not info:
        return '<div class="viz-empty">Pick a run.</div>', ""
    s, k = info["summary"], info["k"]
    a = s.get("ALL", {})
    heads = [m for m in (f"hit@{k}", f"recall@{k}", "mrr", "citations_valid", "cites_when_expected", "keypoint_recall",
                         "faithfulness", "behavior_correct") if a.get(m) is not None]
    tiles = V.tiles([(nice(m), V.fmt(a[m], 3), f"95% CI {a[m + '_ci'][0]}–{a[m + '_ci'][1]} · n={a.get(m + '_n')}"
                      if a.get(m + "_ci") else f"n={a.get(m + '_n')}") for m in heads] +
                    ([("latency (s)", V.fmt(a.get("latency_s")), "")] if a.get("latency_s") is not None else []))
    cfg = info["meta"]
    cfg_line = (f'<div class="viz kv">{V.esc(info["mode"])} · {a.get("n")} questions · k = {k} · embedding '
                f'<code>{V.esc(cfg.get("embedding", "?"))}</code> · model <code>{V.esc(cfg.get("model", "?"))}</code>'
                + (f' · judge <code>{V.esc(info["judge"])}</code>' if info["judge"] else "") +
                (f' · {V.esc(cfg.get("timestamp", ""))}' if cfg.get("timestamp") else "") + "</div>")
    types = sorted(t for t in s if t != "ALL")
    vals = [[s[t].get(m) for m in heads] for t in ["ALL"] + types]
    ns = [[s[t].get(m + "_n") for m in heads] for t in ["ALL"] + types]
    heat = V.card("Scorecard by question type", V.heat_table(["ALL"] + types, [nice(m) for m in heads], vals, ns=ns),
                  "Darker = higher. Read small groups (n under 10) as a hint, not a result.")
    recs = list(records(run).values())
    scored = [r for r in recs if r.get("keypoint_recall") is not None or r.get("faithfulness") is not None]
    weak = sorted(scored, key=lambda r: (r.get("keypoint_recall") or 0) + (r.get("faithfulness") or 0)
                  + (0 if r.get("behavior_correct") is False else 0.5))[:12]
    wrows = [[V.esc(r["id"]), V.esc(r["question_type"]), V.esc(r["question"][:90]), V.fmt(r.get("keypoint_recall")),
              V.fmt(r.get("faithfulness")),
              V.badge("right", "good") if r.get("behavior_correct") else (V.badge("wrong", "bad") if r.get("behavior_correct") is False else "–")]
             for r in weak]
    weak_html = V.card("Weakest answers (open them in Evidence trace → Evaluation record)",
                       V.table(["id", "type", "question", "key points", "faithful", "behaviour"], wrows)) if wrows else ""
    misses = [r for r in recs if r.get(f"hit@{k}") == 0.0]
    miss_html = V.card(f"Retrieval misses ({len(misses)})", V.table(["id", "type", "question", "first gold rank"],
                       [[V.esc(r["id"]), V.esc(r["question_type"]), V.esc(r["question"][:100]), V.fmt(r.get("first_gold_rank"))]
                        for r in misses])) if misses else ""
    # layer 4: human calibration
    sheet = info["path"] / "human_labels.csv"
    if sheet.exists():
        st = agreement_stats(sheet)
        filled = max(st["behavior_n"], st["faithful_n"], st["kp_mae_n"])
        if filled:
            cal = V.tiles([("Behaviour agreement", V.fmt(st["behavior"]), f"n={st['behavior_n']}"),
                           ("Faithfulness agreement", V.fmt(st["faithful"]), f"n={st['faithful_n']}"),
                           ("Key-point recall MAE", V.fmt(st["kp_mae"]), f"n={st['kp_mae_n']} · lower is better")])
            note = "Agreement ≥ 0.8 and MAE ≤ 0.15 mean the judge's numbers on the full set can be trusted."
        else:
            cal = V.badge(f"0 of {st['rows']} rows labelled yet", "warn")
            note = (f"Fill in the human_* columns of <code>{V.esc(str(sheet.relative_to(VAULT)))}</code> "
                    "(yes/no, and a 0–1 key-point recall), then press Refresh.")
        cal_html = V.card("Judge calibration against human labels (layer 4)", cal, note)
    else:
        cal_html = V.card("Judge calibration against human labels (layer 4)", V.badge("no human_labels.csv in this run"),
                          "Start a judged run with “Human sample” above 0 to get a sheet to label.")
    md = (info["path"] / "report.md").read_text(encoding="utf-8") if (info["path"] / "report.md").exists() else ""
    if (info["path"] / "compare.md").exists():
        md += "\n\n---\n\n" + (info["path"] / "compare.md").read_text(encoding="utf-8")
    return cfg_line + tiles + heat + '<div class="cols">' + weak_html + cal_html + "</div>" + miss_html, md


# ================================================================== page
INTRO = """<div id="dash-header"><h1>MovementRAG dashboard</h1>
<p>Index building · method comparison · evidence trace · automated evaluation. The chat itself runs separately (<code>app.py</code>).</p></div>"""


def build() -> gr.Blocks:
    """The dashboard on its own (python3 _rag/dashboard.py)."""
    with gr.Blocks(title="MovementRAG dashboard") as demo:
        gr.HTML(INTRO)
        with gr.Row():
            status = gr.HTML(status_html())
            gr.Button("↻ Refresh", size="sm", scale=0).click(status_html, outputs=status)
        with gr.Tabs():
            tabs(demo, status)
    return demo


def tabs(demo: gr.Blocks, status: gr.HTML | None = None):
    """The four dashboard tabs, added inside an open gr.Tabs() of `demo` (here, or after the chat in
    app.py). Without a status bar from the caller, tab 1 gets its own. Online (public()) the buttons
    that rebuild the index or start evaluation jobs are hidden, and refused if called anyway."""
    ro = public()
    stat = status_html if status is not None else (lambda: status_html(chat_link=False))
    a0, b0 = default_pair()
    choices = run_choices()
    types = sorted({q["question_type"] for q in questions()})
    test_qs = [(f"{q['id']} · {q['question_type']} · {q['question'][:80]}", q["question"]) for q in questions()]
    doc_types = ["All"] + sorted({c["metadata"]["doc_type"] for c in chunks()})

    # ---------------------------------------------------------- 1
    with gr.Tab("1 · Index building"):
        if status is None:
            with gr.Row():
                status = gr.HTML(stat())
                gr.Button("↻ Refresh", size="sm", scale=0).click(stat, outputs=status)
        gr.Markdown("`notes/` + Wikipedia + manual records → **build_chunks.py** → `chunks.jsonl` → "
                    "**load_chroma.py** (bge-small embeddings) → ChromaDB." +
                    (" This online copy is read-only; the index is rebuilt on the Mac." if ro else
                     " Rebuild after editing notes."))
        with gr.Row(visible=not ro):
            b_build = gr.Button("1 · Build chunks", size="sm")
            b_load = gr.Button("2 · Sync ChromaDB", size="sm")
            b_audit = gr.Button("Audit notes", size="sm")
            b_all = gr.Button("Rebuild all + retrieval check", variant="primary", size="sm")
            b_stop = gr.Button("Stop", size="sm", variant="stop")
        build_log = gr.Textbox(label="Build log", visible=not ro, lines=3, max_lines=16, autoscroll=True, interactive=False,
                               placeholder="Output of the build scripts appears here.")
        ix_tiles = gr.HTML()
        ix_charts = gr.HTML()
        ix_note_md = gr.Markdown()
        ix_notes = gr.Dataframe(headers=["folder", "note", "chunks", "words", "words/chunk", "tiny chunks", "questions"],
                                interactive=False, max_height=360, label="Notes in the index")
        with gr.Accordion("Chunk explorer", open=False):
            with gr.Row():
                cx_text = gr.Textbox(label="Search text or chunk ID", placeholder="e.g. abhinaya", scale=3)
                cx_type = gr.Dropdown(doc_types, value="All", label="Document type", scale=1)
                cx_topic = gr.Dropdown([ALL] + TOPICS, value=ALL, label="Topic", scale=1)
            cx_rows = gr.Dataframe(headers=["id", "title > section", "type", "words", "file"], interactive=False,
                                   max_height=300, label="Matches (first 300); click a row")
            cx_id = gr.Textbox(label="Chunk ID")
            cx_detail = gr.HTML()
        ix_outputs = [ix_tiles, ix_charts, ix_note_md, ix_notes]
        jobs = [b.click(fn, outputs=build_log) for b, fn in
                ((b_build, run_build), (b_load, run_load), (b_audit, run_audit), (b_all, run_rebuild_all))]
        for j in jobs:
            j.then(index_overview, outputs=ix_outputs).then(stat, outputs=status)
        b_stop.click(None, cancels=jobs)
        for comp in (cx_text, cx_type, cx_topic):
            comp.change(chunk_search, [cx_text, cx_type, cx_topic], cx_rows)
        cx_rows.select(_row_id, None, cx_id)
        cx_id.change(chunk_detail, cx_id, cx_detail)

    # ---------------------------------------------------------- 2
    with gr.Tab("2 · Method comparison"):
        gr.Markdown("### Retrieval methods on the test set\nComputed live from ChromaDB and `chunks.jsonl`; "
                    "no language model needed. Gold chunk IDs come from `_rag/questions/seed_questions.jsonl`.")
        with gr.Row():
            mc_metric = gr.Radio([("Recall@k", "recall"), ("Hit@k", "hit"), ("nDCG@k", "ndcg")], value="recall",
                                 label="Metric", scale=2)
            mc_k = gr.Slider(1, 20, value=K, step=1, label="k for the table", scale=2)
            mc_go = gr.Button("Compare retrieval methods", variant="primary", scale=1)
        mc_out = gr.HTML('<div class="viz-empty">Press “Compare retrieval methods” (about 10 s the first time).</div>')
        mc_go.click(method_comparison, [mc_metric, mc_k], mc_out)
        mc_metric.change(method_comparison, [mc_metric, mc_k], mc_out)
        mc_k.release(method_comparison, [mc_metric, mc_k], mc_out)

        gr.Markdown("### Saved evaluation runs, side by side\nEach run is a folder in `_rag/eval/` "
                    "(made by `evaluate.py`, on the Mac or on HPC). Pick up to four.")
        with gr.Row():
            rc_runs = gr.Dropdown(choices, value=[x for x in (a0, b0) if x], multiselect=True, max_choices=4,
                                  label="Runs", scale=4)
            rc_tm = gr.Dropdown([("key-point recall", "keypoint_recall"), ("faithfulness", "faithfulness"),
                                 ("behaviour correct", "behavior_correct"), ("recall@k", "recall@K"), ("MRR", "mrr")],
                                value="keypoint_recall", label="Metric by question type", scale=2)
        rc_out = gr.HTML()
        for comp in (rc_runs, rc_tm):
            comp.change(runs_comparison, [rc_runs, rc_tm], rc_out)

        gr.Markdown("### Paired comparison of two runs\nSame questions in both runs: Δ per question, bootstrap CI and "
                    "sign test, exactly as `evaluate.py --compare A B`.")
        with gr.Row():
            pc_a = gr.Dropdown(choices, value=a0, label="A (baseline)")
            pc_b = gr.Dropdown(choices, value=b0, label="B (candidate)")
        pc_out = gr.HTML()
        for comp in (pc_a, pc_b):
            comp.change(paired, [pc_a, pc_b], pc_out)

    # ---------------------------------------------------------- 3
    with gr.Tab("3 · Evidence trace"):
        with gr.Tabs():
            with gr.Tab("Live question"):
                with gr.Row():
                    tq = gr.Textbox(label="Question", placeholder="What are the four types of abhinaya?", scale=4)
                    tpick = gr.Dropdown(test_qs, value=None, label="…or pick a test question", scale=3)
                with gr.Row():
                    ttopic = gr.Dropdown([ALL] + TOPICS, value=ALL, label="Topic filter")
                    tk = gr.Slider(1, 12, value=K, step=1, label="k (sources sent)")
                    tmax = gr.Slider(0.2, 1.0, value=CFG["retrieval"]["max_distance"], step=0.01, label="max distance")
                with gr.Row():
                    t_ret = gr.Button("1 · Trace retrieval", variant="primary")
                    t_gen = gr.Button("2 · Generate answer")
                    t_gro = gr.Button("3 · Check groundedness (judge)", visible=judge_on())
                t_pipe = gr.HTML()
                t_answer = gr.HTML()
                t_ground = gr.HTML()
                gr.Markdown("**Sources sent to the model** (click to expand)")
                t_sources = gr.HTML()
                with gr.Accordion("Exact prompt sent to the model", open=False):
                    t_prompt = gr.Code(language=None, lines=14, max_lines=40, interactive=False)
                with gr.Accordion("All candidates", open=True):
                    t_cands = gr.HTML()
                t_state = gr.State({})
                trace_io = ([tq, ttopic, tk, tmax], [t_pipe, t_cands, t_prompt, t_sources, t_answer, t_state])
                tpick.input(lambda x: x or gr.update(), tpick, tq).then(trace_retrieval, *trace_io) \
                    .then(lambda: "", outputs=t_ground)
                for ev in (t_ret.click, tq.submit):
                    ev(trace_retrieval, *trace_io).then(lambda: "", outputs=t_ground)
                t_gen.click(trace_answer, t_state, [t_answer, t_sources, t_state]).then(lambda: "", outputs=t_ground)
                t_gro.click(trace_ground, t_state, t_ground)

            with gr.Tab("Evaluation record"):
                with gr.Row():
                    er_run = gr.Dropdown(choices, value=b0, label="Run")
                    er_filter = gr.Dropdown(list(FILTERS), value="All questions", label="Show")
                    er_other = gr.Dropdown([("(none)", "")] + choices, value=a0 or "", label="Compare with run")
                er_q = gr.Dropdown([], label="Question")
                er_out = gr.HTML()
                for comp in (er_run, er_filter):
                    comp.change(record_choices, [er_run, er_filter], er_q)
                for comp in (er_q, er_other):
                    comp.change(record_view, [er_run, er_q, er_other], er_out)

    # ---------------------------------------------------------- 4
    with gr.Tab("4 · Automated evaluation"):
        if ro:
            gr.Markdown("Saved evaluation runs (made by `_rag/evaluate.py` on the Mac or on HPC). "
                        "Starting new runs is only possible in the local dashboard.")
        gr.Markdown(visible=not ro, value="Runs `_rag/evaluate.py` with the model servers in `rag_config.toml` ([llm], [judge]). "
                    "Results land in `_rag/eval/<time>-dash…`. Full judged runs of 100 questions take a while on "
                    "Ollama; on HPC use `hpc/eval.sbatch` and `hpc/sync.sh unpack` instead, and they show up here too.")
        with gr.Row(visible=not ro):
            ev_mode = gr.Radio(list(MODES), value=list(MODES)[0], label="What to run", scale=3)
            with gr.Column(scale=2):
                ev_types = gr.CheckboxGroup(types, label="Question types (none = all)")
                with gr.Row():
                    ev_limit = gr.Number(0, label="Limit (0 = all)", precision=0, minimum=0)
                    ev_k = gr.Number(K, label="k", precision=0, minimum=1)
                    ev_workers = gr.Number(1, label="Workers", precision=0, minimum=1, maximum=16)
                    ev_human = gr.Number(0, label="Human sample", precision=0, minimum=0)
        with gr.Row(visible=not ro):
            ev_go = gr.Button("Run evaluation", variant="primary")
            ev_stop = gr.Button("Stop", variant="stop")
        ev_log = gr.Textbox(label="Log", visible=not ro, lines=3, max_lines=18, autoscroll=True, interactive=False,
                            placeholder="evaluate.py output appears here.")
        ev_hist = gr.HTML()
        with gr.Row():
            ev_run = gr.Dropdown(choices, value=b0, label="Run report", scale=4)
            ev_ref = gr.Button("↻ Refresh runs", scale=1)
        ev_report = gr.HTML()
        with gr.Accordion("report.md (+ compare.md)", open=False):
            ev_md = gr.Markdown()

        def refresh_runs(compare_runs, a, b, er, rep, newest=False):
            """New runs appear in every run dropdown; current picks are kept if they still exist."""
            ch = run_choices()
            names = {v for _, v in ch}
            keep = lambda v: v if v in names else (ch[0][1] if ch else None)
            return [gr.update(choices=ch, value=[x for x in (compare_runs or []) if x in names]),
                    gr.update(choices=ch, value=keep(a)), gr.update(choices=ch, value=keep(b)),
                    gr.update(choices=ch, value=keep(er)),
                    gr.update(choices=ch, value=ch[0][1] if newest and ch else keep(rep)),
                    gr.update(choices=[("(none)", "")] + ch), history_html()]

        run_dds = [rc_runs, pc_a, pc_b, er_run, ev_run]
        ev_job = ev_go.click(start_eval, [ev_mode, ev_limit, ev_types, ev_workers, ev_human, ev_k], ev_log)
        ev_job.then(lambda *v: refresh_runs(*v, newest=True), run_dds, run_dds + [er_other, ev_hist])
        ev_stop.click(None, cancels=[ev_job])
        ev_ref.click(refresh_runs, run_dds, run_dds + [er_other, ev_hist])
        ev_run.change(report_html, ev_run, [ev_report, ev_md])

    # first paint
    demo.load(index_overview, outputs=ix_outputs)
    demo.load(chunk_search, [cx_text, cx_type, cx_topic], cx_rows)
    demo.load(runs_comparison, [rc_runs, rc_tm], rc_out)
    demo.load(paired, [pc_a, pc_b], pc_out)
    demo.load(record_choices, [er_run, er_filter], er_q)
    demo.load(history_html, outputs=ev_hist)
    demo.load(report_html, ev_run, [ev_report, ev_md])


def run_build():
    yield from run_stream(["python3", "_rag/build_chunks.py"])


def run_load():
    yield from run_stream(["python3", "_rag/load_chroma.py"])


def run_audit():
    yield from run_stream(["python3", "_rag/audit_notes.py"])


def run_rebuild_all():
    yield from run_stream(["python3", "_rag/build_chunks.py"], ["python3", "_rag/load_chroma.py"],
                          ["python3", "_rag/audit_notes.py"], ["python3", "_rag/evaluate.py", "--retrieval-only"])


def _row_id(evt: gr.SelectData) -> str:
    """Clicked row in the chunk explorer → its chunk ID (first column)."""
    return (evt.row_value or [""])[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--share", action="store_true", help="temporary public link; needs APP_USERNAME/APP_PASSWORD")
    a = ap.parse_args()
    user, pw = os.environ.get("APP_USERNAME"), os.environ.get("APP_PASSWORD")
    if (a.share or a.host not in ("127.0.0.1", "localhost")) and not (user and pw):
        raise SystemExit("The dashboard can rebuild the index and start jobs: set APP_USERNAME and APP_PASSWORD "
                         "before making it reachable from other machines.")
    collection(CFG["build"]["collection"])          # load ChromaDB + the embedding model once, up front
    from app import theme
    build().queue(default_concurrency_limit=2).launch(
        server_name=a.host, server_port=a.port, share=a.share,
        auth=(user, pw) if user and pw and (a.share or a.host not in ("127.0.0.1", "localhost")) else None,
        theme=theme(), css_paths=[RAG / "dashboard.css"])


if __name__ == "__main__":
    main()
