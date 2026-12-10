#!/usr/bin/env python3
"""STEP 5b: retrieval ablations. Which retriever and which k should the chat use?

Layer 1 of the scorecard (evaluate.py --retrieval-only) measures the retriever the chat actually
uses: bge-small embeddings in ChromaDB. This script holds the 90 answerable seed questions fixed
and varies the retriever, so the choice of embedding model, lexical vs dense search and k is backed
by numbers rather than assumed. No LLM is needed; it runs on a laptop CPU in about a minute.

Variants (all rank the same 1,595 chunks in _rag/chunks.jsonl)
  dense-bge      BAAI/bge-small-en-v1.5, cosine similarity (what the chat uses)
  dense-minilm   all-MiniLM-L6-v2, cosine similarity (ChromaDB's default embedding)
  bm25           Okapi BM25 (k1 = 1.5, b = 0.75) over lower-cased word tokens
  hybrid-rrf     reciprocal rank fusion of dense-bge and bm25: score = sum 1 / (60 + rank)

Metrics: hit@k, recall@k, MRR and nDCG@k (definitions in evaluate.rank_metrics) for k = 3, 6, 10,
each with a 95% bootstrap interval, plus a paired bootstrap difference against dense-bge @ k = 6.
It also checks whether the closest-chunk distance can tell answerable from unanswerable questions
(AUROC), which decides whether a distance threshold could replace the model's own "not covered".

  python3 _rag/ablate_retrieval.py                       # writes _rag/eval/retrieval-ablation/
  python3 _rag/ablate_retrieval.py --out report/data     # e.g. next to the report
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from evaluate import QUESTIONS, bootstrap_ci, rank_metrics
from rag import EMBED_MODELS, RAG, VAULT

CHUNKS = RAG / "chunks.jsonl"
KS = (3, 6, 10)
DEPTH = 20                       # ranks kept per question (MRR looks at the top 20, as in evaluate.py)
TOKEN = re.compile(r"[a-z0-9]+")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ------------------------------------------------------------------ retrievers
def dense_rankings(model_id: str, docs: list[str], queries: list[str]) -> tuple[list[list[int]], list[float]]:
    """Top-DEPTH chunk indices per query by cosine similarity, and the cosine *distance* of the best hit."""
    import numpy as np
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_id)
    d = m.encode(docs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    q = m.encode(queries, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    sims = q @ d.T
    order = np.argsort(-sims, axis=1)[:, :DEPTH]
    return order.tolist(), [float(1 - sims[i, order[i, 0]]) for i in range(len(queries))]


class BM25:
    """Okapi BM25, written out so the ablation needs no extra dependency."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(TOKEN.findall(t.lower())) for t in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = sum(self.lens) / len(self.lens)
        df = Counter(w for tf in self.tfs for w in tf)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def rank(self, query: str) -> list[int]:
        terms = [w for w in TOKEN.findall(query.lower()) if w in self.idf]
        scores = []
        for i, tf in enumerate(self.tfs):
            s = 0.0
            for w in terms:
                f = tf.get(w)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
            scores.append(s)
        return sorted(range(len(scores)), key=lambda i: -scores[i])[:DEPTH]


def rrf(*rankings: list[int], c: int = 60) -> list[int]:
    """Reciprocal rank fusion (Cormack et al., 2009): rewards chunks ranked high by any retriever."""
    score: dict[int, float] = {}
    for r in rankings:
        for pos, i in enumerate(r):
            score[i] = score.get(i, 0.0) + 1 / (c + pos + 1)
    return sorted(score, key=lambda i: -score[i])[:DEPTH]


# ------------------------------------------------------------------ scoring
def auroc(pos: list[float], neg: list[float]) -> float:
    """Probability that a random unanswerable question (pos) is farther from its best chunk than an answerable one."""
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def paired_diff(a: list[float], b: list[float], reps: int = 2000) -> dict:
    d = [y - x for x, y in zip(a, b)]
    return {"delta": round(sum(d) / len(d), 3), "ci": bootstrap_ci(d, reps),
            "better": sum(x > 0 for x in d), "worse": sum(x < 0 for x in d)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RAG / "eval" / "retrieval-ablation"))
    args = ap.parse_args()

    chunks = load_jsonl(CHUNKS)
    ids = [c["id"] for c in chunks]
    docs = [c["document"] for c in chunks]
    qs = [q for q in load_jsonl(QUESTIONS) if q.get("status", "approved") == "approved"]
    texts = [q["question"] for q in qs]

    bge, bge_top = dense_rankings(EMBED_MODELS["bge"], docs, texts)
    mini, mini_top = dense_rankings("sentence-transformers/all-MiniLM-L6-v2", docs, texts)
    bm = BM25(docs)
    lex = [bm.rank(t) for t in texts]
    variants = {"dense-bge": bge, "dense-minilm": mini, "bm25": lex,
                "hybrid-rrf": [rrf(a, b) for a, b in zip(bge, lex)]}

    answerable = [i for i, q in enumerate(qs) if q.get("answerable") and q.get("source_chunk_ids")]
    per_q: dict[str, dict[int, list[dict]]] = {}
    table = []
    for name, ranks in variants.items():
        per_q[name] = {}
        for k in KS:
            rows = [rank_metrics([ids[j] for j in ranks[i]], qs[i]["source_chunk_ids"], k) for i in answerable]
            per_q[name][k] = rows
            row = {"variant": name, "k": k, "n": len(rows)}
            for m in (f"hit@{k}", f"recall@{k}", "mrr", f"ndcg@{k}"):
                xs = [r[m] for r in rows]
                row[m.split("@")[0]] = round(sum(xs) / len(xs), 3)
                row[m.split("@")[0] + "_ci"] = bootstrap_ci(xs)
            table.append(row)

    # paired differences against the deployed configuration (dense-bge, k = 6)
    base = per_q["dense-bge"][6]
    paired = {}
    for name in variants:
        for k in KS:
            if (name, k) == ("dense-bge", 6):
                continue
            rows = per_q[name][k]
            paired[f"{name}@{k}"] = {m: paired_diff([r[f"{m}@6" if m != "mrr" else m] for r in base],
                                                    [r[f"{m}@{k}" if m != "mrr" else m] for r in rows])
                                     for m in ("recall", "mrr")}

    # by question type at k = 6
    by_type = {}
    for name in variants:
        groups: dict[str, list[dict]] = {}
        for i, r in zip(answerable, per_q[name][6]):
            groups.setdefault(qs[i]["question_type"], []).append(r)
        by_type[name] = {t: {"n": len(rs), "recall": round(sum(r["recall@6"] for r in rs) / len(rs), 3),
                             "mrr": round(sum(r["mrr"] for r in rs) / len(rs), 3)} for t, rs in groups.items()}

    # can the best-hit distance flag unanswerable questions?
    sep = {}
    for name, tops in (("dense-bge", bge_top), ("dense-minilm", mini_top)):
        pos = [tops[i] for i, q in enumerate(qs) if not q.get("answerable")]
        neg = [tops[i] for i, q in enumerate(qs) if q.get("answerable")]
        sep[name] = {"auroc": round(auroc(pos, neg), 3),
                     "unanswerable": sorted(round(x, 4) for x in pos),
                     "answerable": sorted(round(x, 4) for x in neg)}

    out = Path(args.out)
    if not out.is_absolute():
        out = VAULT / out
    out.mkdir(parents=True, exist_ok=True)
    result = {"questions": len(qs), "answerable": len(answerable), "chunks": len(chunks),
              "table": table, "paired_vs_dense_bge_k6": paired, "by_type_k6": by_type,
              "distance_separation": sep}
    (out / "retrieval_ablation.json").write_text(json.dumps(result, indent=1))

    lines = ["| variant | k | hit@k | recall@k | MRR | nDCG@k |", "|---|---|---|---|---|---|"]
    for r in table:
        lines.append(f"| {r['variant']} | {r['k']} | {r['hit']} | {r['recall']} {r['recall_ci']} | "
                     f"{r['mrr']} {r['mrr_ci']} | {r['ndcg']} |")
    lines += ["", "Distance AUROC (unanswerable vs answerable): "
              + ", ".join(f"{n} {v['auroc']}" for n, v in sep.items())]
    (out / "retrieval_ablation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out}/retrieval_ablation.json")


if __name__ == "__main__":
    main()
