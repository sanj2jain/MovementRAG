#!/usr/bin/env python3
"""STEP 5: measure how good the system is, on the approved seed questions (strategy: docs/EVALUATION.md).

Each question in _rag/questions/seed_questions.jsonl comes with a reference answer, 2–5 key points
and the IDs of the chunks that contain the answer ("gold" chunks). This script runs every question
through the same pipeline the chat uses (rag.answer) and scores it in layers, so a low number tells
you *which* step to fix: retrieval (layer 1) or the model's writing (layers 2–3).

  python3 _rag/evaluate.py --retrieval-only          # layer 1 only: no model server needed
  python3 _rag/evaluate.py                           # all layers: retrieval, answers, citations, judge
  python3 _rag/evaluate.py --limit 10 --types factual,unanswerable
  python3 _rag/evaluate.py --no-judge                # answers + rule-based checks, skip the LLM judge
  python3 _rag/evaluate.py --workers 8               # parallel requests (use with vLLM)
  python3 _rag/evaluate.py --human-sample 20         # also write a sheet for hand-labelling the judge
  python3 _rag/evaluate.py --no-retrieval            # baseline A: same model, no sources (closed book)
  python3 _rag/evaluate.py --compare _rag/eval/<A> _rag/eval/<B>   # paired comparison of two runs

Layers
  1. Retrieval   hit@k, recall@k, MRR, nDCG@k against source_chunk_ids        (deterministic)
  2. Citations   valid numbers, cites something when it should                 (deterministic)
  3. Judge       key-point recall, faithfulness to the sources, right behaviour (LLM, [judge] in config)
  4. Human       a CSV of judge verdicts to check by hand, and agreement once it is filled in

Every average comes with a 95% bootstrap confidence interval over questions, because with 100
questions (6 synthesis, 10 unanswerable) a few points of difference can be noise.

Closed-book baseline (--no-retrieval): the model answers with no sources, under a prompt without the
citation rules ([llm].closed_book_prompt). Retrieval still runs, but only so the judge can check the
answer's claims against the same top-k chunks the RAG run would have used: "faithfulness" then means
"supported by the corpus". The unanswerable questions are out of the *corpus*, not unknowable, so a
closed-book answer to them isn't scored right or wrong (behavior_correct = None); compare the
`declined` rate instead.

Writes _rag/eval/<timestamp>/ with eval.jsonl (one record per question, FORMAT.md layout plus scores),
summary.json (means and 95% CIs), run.json (settings, models and prompts) and report.md.
--compare A B writes compare.md into B: per-metric paired differences with bootstrap CIs and sign tests.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from rag import CFG, CITATION, RAG, Turn, answer, collection, complete, retrieve, sources_block

QUESTIONS = RAG / "questions" / "seed_questions.jsonl"
DECLINE_TYPES = {"unanswerable"}          # question types where a good answer cites nothing
# What a correct answer *does* for each tricky question type; the judge checks this ("behaviour")
EXPECTED = {
    "unanswerable": "say plainly that the notes don't cover it, and not guess or invent an answer",
    "false_premise": "correct the wrong assumption in the question, then give the right information",
    "partial": "answer the part the notes cover and say clearly which part is missing",
}
DEFAULT_EXPECTED = "answer the question directly from the sources, with citations"
# Closed-book baseline: there are no sources to cite, so a direct, correct answer is the right behaviour.
CLOSED_BOOK_EXPECTED = "answer the question directly and accurately, or say plainly that it doesn't know"
CLOSED_BOOK_PROMPT = CFG["llm"].get("closed_book_prompt") or (
    "You answer questions about dance and movement. Start with the direct answer. Keep it under 200 words.\n"
    "If you don't know the answer, say so plainly and don't guess.")


# ------------------------------------------------------------------ layer 1: retrieval
def rank_metrics(ranked_ids: list[str], gold: list[str], k: int) -> dict:
    """Standard search metrics, given the result list and the chunks that *should* be found.

    hit@k     did at least one gold chunk make the top k? (k = what the model gets to read)
    recall@k  what share of the gold chunks made the top k?
    MRR       1 / position of the first gold chunk (1st → 1.0, 2nd → 0.5, 4th → 0.25, none → 0)
    nDCG@k    like recall, but finds near the top count more (log-discounted by position)
    """
    gold = set(gold)
    ranks = [i + 1 for i, cid in enumerate(ranked_ids) if cid in gold]
    hits_k = [r for r in ranks if r <= k]
    dcg = sum(1 / math.log2(r + 1) for r in hits_k)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return {
        f"hit@{k}": float(bool(hits_k)),
        f"recall@{k}": len(hits_k) / len(gold),
        "mrr": 1 / ranks[0] if ranks else 0.0,
        f"ndcg@{k}": dcg / idcg if idcg else 0.0,
        "first_gold_rank": ranks[0] if ranks else None,
    }


def eval_retrieval(q: dict, k: int) -> dict:
    """Rank over the raw top-20 (no distance cut-off) and record the closest distance.

    top_distance is kept for every question, including unanswerable ones: comparing the two groups
    shows whether a distance threshold could ever detect "not in the notes" (so far it can't).
    """
    res = collection(CFG["build"]["collection"]).query(query_texts=[q["question"]], n_results=20,
                                                       include=["distances"])
    ids, dists = res["ids"][0], res["distances"][0]
    out = {"top_distance": round(dists[0], 4) if dists else None,
           "ranked_ids": ids[:k]}
    if q.get("answerable") and q.get("source_chunk_ids"):
        out.update(rank_metrics(ids, q["source_chunk_ids"], k))
    return out


# ------------------------------------------------------------------ layer 2: citations
def eval_citations(q: dict, turn) -> dict:
    """Rule-based checks on the [n] markers; no model needed.

    citations_valid      every [n] points to a source that was actually given (no [7] of 6)
    cites_when_expected  an answerable question got at least one citation
    """
    nums = [int(n) for n in CITATION.findall(turn.answer)]
    valid = all(1 <= n <= len(turn.sources) for n in nums)
    out = {"citations": sorted(set(nums)), "citations_valid": valid,
           "words": len(turn.answer.split())}
    if q["question_type"] in DECLINE_TYPES:
        out["cites_when_expected"] = None
    else:
        out["cites_when_expected"] = bool(nums)
    return out


# ------------------------------------------------------------------ layer 3: LLM judge
# A second model (the [judge] in the config, ideally larger than the one being graded) reads each
# answer and grades it. Two short, focused prompts per answer are more reliable than one long rubric:
#   correctness  : which key points does the answer state? did it behave right for the question type?
#   groundedness : split the answer into claims; is each claim supported by the numbered sources?
# The judge must reply in JSON so the scores can be computed automatically.
CORRECTNESS_PROMPT = """You grade answers from a dance-knowledge assistant. Be strict and literal.

For each KEY POINT, decide whether the MODEL ANSWER states it (paraphrase is fine; a vague hint is not).
Then decide whether the answer shows the EXPECTED BEHAVIOUR for this question type.

Return only JSON:
{"key_points": [{"point": "<key point>", "covered": true|false}],
 "behavior": "answered" | "declined" | "corrected_premise" | "partial",
 "behavior_correct": true|false,
 "notes": "<one short sentence>"}"""

GROUNDEDNESS_PROMPT = """You check whether an answer is supported by its sources. Split the MODEL ANSWER into
its factual claims (ignore politeness and statements that the sources don't cover something).
For each claim, decide whether the numbered SOURCES support it. A claim with a citation must be
supported by the cited source; a claim the sources don't contain is unsupported even if it is true.

Return only JSON:
{"claims": [{"claim": "<claim>", "supported": true|false}]}"""


def parse_json(text: str) -> dict | None:
    """Return the last top-level JSON object in the text (judges sometimes add prose around it)."""
    found, i = None, text.find("{")
    while i != -1:
        depth, in_str, esc, end = 0, False, False, None
        for j in range(i, len(text)):
            ch = text[j]
            if in_str:
                esc, in_str = (not esc and ch == "\\"), (in_str if esc or ch != '"' else False)
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = j
                    break
        if end is None:
            break
        try:
            obj = json.loads(text[i:end + 1])
            if isinstance(obj, dict):
                found = obj
            i = text.find("{", end + 1)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)
    return found


def judge_call(system: str, user: str) -> dict | None:
    """Ask the judge; if its reply has no readable JSON, ask once more for JSON only."""
    msgs =[{"role": "system", "content": system}, {"role": "user", "content": user}]
    for attempt in range(2):
        out = parse_json(complete(msgs, section="judge"))
        if out is not None:
            return out
        msgs = msgs + [{"role": "user", "content": "Return only the JSON object, nothing else."}]
    return None


def eval_judge(q: dict, turn, closed_book: bool = False) -> dict:
    """Layer 3 scores.

    keypoint_recall   key points the judge marks as stated ÷ all key points   (correctness)
    faithfulness      supported claims ÷ all claims                           (no hallucination)
    behavior_correct  did it answer / decline / correct the premise as this question type requires
    declined          1 if the judge classed the answer as a refusal ("not covered" / "don't know")

    closed_book: the answer was written without sources (baseline A). turn.sources still holds the
    retrieved chunks, so groundedness is checked against the corpus; see the module docstring.
    """
    if closed_book:
        expected = (EXPECTED["false_premise"] if q["question_type"] == "false_premise"
                    else CLOSED_BOOK_EXPECTED)
    else:
        expected = EXPECTED.get(q["question_type"], DEFAULT_EXPECTED)
    kps = q.get("key_points") or []
    c = judge_call(CORRECTNESS_PROMPT,
                   f"QUESTION ({q['question_type']}): {q['question']}\n\nEXPECTED BEHAVIOUR: {expected}\n\n"
                   f"REFERENCE ANSWER:\n{q.get('reference_answer', '')}\n\n"
                   "KEY POINTS:\n" + "\n".join(f"- {k}" for k in kps) +
                   f"\n\nMODEL ANSWER:\n{turn.answer}")
    g = judge_call(GROUNDEDNESS_PROMPT,
                   f"{sources_block(turn.sources)}\n\nMODEL ANSWER:\n{turn.answer}")
    out = {"judge_ok": c is not None and g is not None}
    if c:
        flags = [bool(x.get("covered")) for x in c.get("key_points", [])][:len(kps)] if kps else []
        out.update(key_points_judged=c.get("key_points", []),
                   keypoint_recall=(sum(flags) / len(kps)) if kps else None,
                   behavior=c.get("behavior"), behavior_correct=bool(c.get("behavior_correct")),
                   declined=float(c.get("behavior") == "declined"),
                   judge_notes=c.get("notes", ""))
        if closed_book and q["question_type"] in DECLINE_TYPES:
            out["behavior_correct"] = None     # out of the corpus ≠ unknowable; see the docstring
    if g:
        claims = g.get("claims", [])
        out.update(claims=claims,
                   faithfulness=(sum(bool(x.get("supported")) for x in claims) / len(claims)) if claims else 1.0,
                   unsupported=[x.get("claim") for x in claims if not x.get("supported")])
    return out


# ------------------------------------------------------------------ run
def closed_book_answer(question: str) -> Turn:
    """Baseline A: the same model and settings, no sources in the prompt.

    The chunks are still retrieved (top k, as in the RAG run) and attached to the Turn, but the model
    never sees them: they are only what the judge checks the answer's claims against.
    """
    t = Turn(question, question)
    t.sources = retrieve(question)
    t.answer = complete([{"role": "system", "content": CLOSED_BOOK_PROMPT},
                         {"role": "user", "content": question}])
    return t


def run_one(q: dict, a) -> dict:
    """Evaluate one question through all enabled layers; returns the question record plus scores."""
    rec = dict(q)
    rec.update(eval_retrieval(q, a.k))
    if a.retrieval_only:
        return rec
    t0 = time.time()
    try:
        turn = closed_book_answer(q["question"]) if a.no_retrieval else answer(q["question"], videos=False)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        return rec
    rec.update(model_answer=turn.answer, retrieved_ids=[s.id for s in turn.sources],
               latency_s=round(time.time() - t0, 2))
    if a.no_retrieval:
        rec["words"] = len(turn.answer.split())   # citation checks don't apply without sources
    else:
        rec.update(eval_citations(q, turn))
    if not a.no_judge:
        try:
            rec.update(eval_judge(q, turn, closed_book=a.no_retrieval))
        except Exception as e:
            rec["judge_error"] = f"{type(e).__name__}: {e}"
    return rec


def mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


METRICS = ["hit@K", "recall@K", "mrr", "ndcg@K", "citations_valid", "cites_when_expected",
           "keypoint_recall", "faithfulness", "behavior_correct", "declined", "latency_s"]
# Shown with confidence intervals in report.md and compared by --compare (the rest are diagnostics).
HEADLINE = ["mrr", "ndcg@K", "citations_valid", "cites_when_expected", "keypoint_recall",
            "faithfulness", "behavior_correct", "declined", "latency_s"]
BOOT = 2000          # bootstrap resamples; fixed seed so reruns give the same intervals


# ------------------------------------------------------------------ statistics
def bootstrap_ci(xs: list[float], reps: int = BOOT, seed: int = 0) -> list[float] | None:
    """95% percentile bootstrap interval for the mean of xs (question-level scores).

    Resample the questions with replacement, recompute the mean, take the 2.5th and 97.5th percentiles.
    It assumes nothing about the distribution, which suits 0/1 and bounded scores. With very few
    questions (e.g. 2 how-to) the interval is wide or degenerate: read it as "not enough data".
    """
    if len(xs) < 2:
        return None
    rnd, n = random.Random(seed), len(xs)
    means = sorted(sum(rnd.choices(xs, k=n)) / n for _ in range(reps))
    return [round(means[int(0.025 * reps)], 3), round(means[int(0.975 * reps) - 1], 3)]


def sign_test(wins: int, losses: int) -> float | None:
    """Two-sided exact sign test: how surprising is this many wins vs losses if neither run is better?

    Ties are dropped (the standard treatment). Returns a p-value; < 0.05 is the usual threshold.
    """
    n = wins + losses
    if n == 0:
        return None
    tail = sum(math.comb(n, i) for i in range(0, min(wins, losses) + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 4)


def values(recs: list[dict], m: str) -> list[float]:
    return [float(r[m]) for r in recs if r.get(m) is not None]


def summarise(recs: list[dict], k: int) -> dict:
    """Average every metric overall ("ALL") and per question type (factual, unanswerable, …).

    Metrics that don't apply to a question (e.g. retrieval for unanswerable ones) are None and
    are left out of the averages. Each metric also gets "<metric>_n" (questions it was measured on)
    and "<metric>_ci" (95% bootstrap interval).
    """
    names = [m.replace("K", str(k)) for m in METRICS]
    groups = defaultdict(list)
    for r in recs:
        groups["ALL"].append(r)
        groups[r["question_type"]].append(r)
    out = {}
    for g, rs in groups.items():
        out[g] = {"n": len(rs)}
        for m in names:
            xs = values(rs, m)
            out[g][m] = mean(xs)
            if xs:
                out[g][f"{m}_n"] = len(xs)
                out[g][f"{m}_ci"] = bootstrap_ci(xs)
    return out


def load_run(folder: Path) -> tuple[dict, dict]:
    """eval.jsonl of a run folder as {question id: record}, plus its run.json (empty for old runs)."""
    recs = {json.loads(l)["id"]: json.loads(l) for l in (folder / "eval.jsonl").open(encoding="utf-8") if l.strip()}
    meta = json.loads((folder / "run.json").read_text()) if (folder / "run.json").exists() else {}
    return recs, meta


def paired_rows(A: dict, B: dict, k: int) -> list[list]:
    """One row per headline metric: [metric, n, mean A, mean B, mean Δ, CI of Δ, better, worse, tied, p].

    A and B are {question id: record} (load_run); only questions scored in both count. Also used
    by the dashboard (dashboard.py), so the page and compare.md always show the same numbers.
    """
    ids = sorted(set(A) & set(B))
    rows = []
    for m in [x.replace("K", str(k)) for x in HEADLINE]:
        pairs = [(float(A[i][m]), float(B[i][m])) for i in ids
                 if A[i].get(m) is not None and B[i].get(m) is not None]
        if not pairs:
            continue
        d = [b - a for a, b in pairs]
        better, worse = sum(x > 1e-9 for x in d), sum(x < -1e-9 for x in d)
        ci = bootstrap_ci(d)
        rows.append([m, len(pairs), mean(a for a, _ in pairs), mean(b for _, b in pairs), mean(d),
                     f"[{ci[0]}, {ci[1]}]" if ci else "", better, worse, len(d) - better - worse,
                     sign_test(better, worse)])
    return rows


def compare(run_a: Path, run_b: Path):
    """Paired comparison of two runs on the questions both scored (e.g. A = closed book, B = RAG).

    For each metric: mean of A, mean of B, mean of the per-question differences B − A with a 95%
    bootstrap CI, and how many questions got better / worse / stayed the same, with a sign test.
    Pairing on the same questions removes question difficulty from the comparison, so it detects
    smaller real differences than comparing two averages would. A CI that excludes 0 (and a sign-test
    p < 0.05) means the difference is unlikely to come from a few lucky questions.
    """
    A, meta_a = load_run(run_a)
    B, meta_b = load_run(run_b)
    ids = sorted(set(A) & set(B))
    if not ids:
        raise SystemExit("the two runs have no questions in common")
    k = meta_b.get("k") or meta_a.get("k") or CFG["retrieval"]["k"]
    rows = paired_rows(A, B, k)
    name = lambda p, meta: f"`{p.name}` ({meta.get('mode', 'unknown mode')}, model `{meta.get('model', '?')}`)"
    L = [f"# Paired comparison, {datetime.now():%Y-%m-%d %H:%M}", "",
         f"- **A:** {name(run_a, meta_a)}", f"- **B:** {name(run_b, meta_b)}",
         f"- {len(ids)} questions in both runs. Δ = B − A per question; CI = 95% paired bootstrap; "
         "p = two-sided exact sign test on better vs worse (ties dropped).", "",
         "| metric | n | A | B | Δ (B−A) | 95% CI of Δ | B better | B worse | tied | sign-test p |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    L += ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in rows]
    L += ["", "Lower is better for `declined` on answerable questions and for `latency_s`; "
          "higher is better for the rest. `n` differs per metric because each applies to different "
          "question types (e.g. behavior_correct is not scored for closed-book unanswerable questions)."]
    path = run_b / "compare.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nwrote {path}")


def write_report(path: Path, summary: dict, recs: list[dict], a, cfg_line: str):
    k = a.k
    cols = ["n"] + [m.replace("K", str(k)) for m in METRICS]   # _n / _ci keys go in the CI table
    present = [c for c in cols if any(summary[g].get(c) is not None for g in summary)]
    L = [f"# MovementRAG evaluation, {datetime.now():%Y-%m-%d %H:%M}", "", cfg_line, "",
         "| group | " + " | ".join(present) + " |", "|---" * (len(present) + 1) + "|"]
    order = ["ALL"] + sorted(x for x in summary if x != "ALL")
    for g in order:
        L.append(f"| {g} | " + " | ".join("" if summary[g].get(c) is None else str(summary[g][c]) for c in present) + " |")
    heads = [m.replace("K", str(k)) for m in HEADLINE]
    heads = [m for m in heads if summary["ALL"].get(m) is not None]
    if heads:
        L += ["", "## 95% confidence intervals", "",
              "Percentile bootstrap over questions (2,000 resamples). `n` is the number of questions the "
              "metric was measured on. Groups with only a few questions give wide intervals.", "",
              "| group | " + " | ".join(heads) + " |", "|---" * (len(heads) + 1) + "|"]
        for g in order:
            cells = []
            for m in heads:
                v, ci, n = summary[g].get(m), summary[g].get(f"{m}_ci"), summary[g].get(f"{m}_n")
                cells.append("" if v is None else f"{v} [{ci[0]}, {ci[1]}] n={n}" if ci else f"{v} n={n}")
            L.append(f"| {g} | " + " | ".join(cells) + " |")
    misses = [r for r in recs if r.get(f"hit@{k}") == 0.0]
    if misses:
        L += ["", f"## Retrieval misses (gold chunk not in top {k})", ""]
        L += [f"- **{r['id']}** {r['question']} (first gold rank: {r.get('first_gold_rank')})" for r in misses]
    scored = [r for r in recs if r.get("keypoint_recall") is not None or r.get("faithfulness") is not None]
    if scored:
        worst = sorted(scored, key=lambda r: (r.get("keypoint_recall") or 0) + (r.get("faithfulness") or 0))[:10]
        L += ["", "## Weakest answers", ""]
        for r in worst:
            L += [f"### {r['id']} ({r['question_type']}): {r['question']}",
                  f"key-point recall {r.get('keypoint_recall')}, faithfulness {r.get('faithfulness')}, "
                  f"behaviour {'ok' if r.get('behavior_correct') else 'wrong'}",
                  "", "> " + (r.get("model_answer") or "").replace("\n", "\n> "), ""]
            if r.get("unsupported"):
                L += ["Unsupported claims: " + "; ".join(map(str, r["unsupported"])), ""]
    errs = [r for r in recs if r.get("error") or r.get("judge_error")]
    if errs:
        L += ["", "## Errors", ""] + [f"- {r['id']}: {r.get('error') or r.get('judge_error')}" for r in errs]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def write_human_sheet(path: Path, recs: list[dict], n: int):
    """Layer 4: a spreadsheet of n random answers with the judge's verdicts and empty columns for yours.

    Fill in the human_* columns, then run `evaluate.py --agreement <file>`. If you and the judge
    mostly agree, the judge's numbers on all 100 questions can be trusted.
    """
    import random
    rows = [r for r in recs if r.get("model_answer")]
    random.Random(0).shuffle(rows)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "question_type", "question", "model_answer", "key_points",
                    "judge_keypoint_recall", "judge_faithfulness", "judge_behavior_correct",
                    "human_keypoint_recall", "human_faithful_yes_no", "human_behavior_correct_yes_no"])
        for r in rows[:n]:
            w.writerow([r["id"], r["question_type"], r["question"], r["model_answer"],
                        " | ".join(r.get("key_points") or []), r.get("keypoint_recall"),
                        r.get("faithfulness"), r.get("behavior_correct"), "", "", ""])


def agreement_stats(sheet: Path) -> dict:
    """Judge vs human on a filled-in sheet: {"rows", "behavior", "faithful", "kp_mae", "*_n"}."""
    rows = list(csv.DictReader(sheet.open(encoding="utf-8")))
    yes = lambda s: str(s).strip().lower() in ("yes", "y", "true", "1")
    pairs = {"behavior": [], "faithful": [], "kp_abs_err": []}
    for r in rows:
        if r["human_behavior_correct_yes_no"]:
            pairs["behavior"].append(yes(r["human_behavior_correct_yes_no"]) == yes(r["judge_behavior_correct"]))
        if r["human_faithful_yes_no"] and r["judge_faithfulness"]:
            pairs["faithful"].append(yes(r["human_faithful_yes_no"]) == (float(r["judge_faithfulness"]) >= 0.999))
        if r["human_keypoint_recall"] and r["judge_keypoint_recall"]:
            pairs["kp_abs_err"].append(abs(float(r["human_keypoint_recall"]) - float(r["judge_keypoint_recall"])))
    return {"rows": len(rows),
            "behavior": mean(pairs["behavior"]), "behavior_n": len(pairs["behavior"]),
            "faithful": mean(pairs["faithful"]), "faithful_n": len(pairs["faithful"]),
            "kp_mae": mean(pairs["kp_abs_err"]), "kp_mae_n": len(pairs["kp_abs_err"])}


def agreement(sheet: Path):
    """Compare a filled-in human sheet with the judge's verdicts."""
    a = agreement_stats(sheet)
    print(f"labelled rows: {a['rows']}")
    print(f"behaviour agreement : {a['behavior']}  (n={a['behavior_n']})")
    print(f"faithful agreement  : {a['faithful']}  (n={a['faithful_n']})")
    print(f"key-point recall MAE: {a['kp_mae']}  (n={a['kp_mae_n']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--k", type=int, default=CFG["retrieval"]["k"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids", help="comma-separated question ids")
    ap.add_argument("--types", help="comma-separated question types")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--human-sample", type=int, default=0, help="write N rows for hand-labelling the judge")
    ap.add_argument("--agreement", help="path to a filled-in human_labels.csv: print judge agreement and exit")
    ap.add_argument("--no-retrieval", action="store_true",
                    help="baseline A: answer without sources (closed book); the judge still checks claims against the corpus")
    ap.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"),
                    help="paired comparison of two run folders (e.g. closed book vs RAG); writes compare.md into RUN_B")
    ap.add_argument("--out", help="output folder (default _rag/eval/<timestamp>)")
    a = ap.parse_args()
    if a.agreement:
        return agreement(Path(a.agreement))
    if a.compare:
        return compare(Path(a.compare[0]), Path(a.compare[1]))
    if a.no_retrieval and a.retrieval_only:
        raise SystemExit("--no-retrieval and --retrieval-only exclude each other")

    qs = [json.loads(l) for l in QUESTIONS.open(encoding="utf-8") if l.strip()]
    qs = [q for q in qs if q.get("status") == "approved"]
    if a.ids:
        keep = set(a.ids.split(","))
        qs = [q for q in qs if q["id"] in keep]
    if a.types:
        keep = set(a.types.split(","))
        qs = [q for q in qs if q["question_type"] in keep]
    qs = qs[:a.limit] if a.limit else qs
    if not qs:
        raise SystemExit("no approved questions match")

    out = Path(a.out) if a.out else RAG / "eval" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    mode = ("retrieval only" if a.retrieval_only else
            ("closed book (no retrieval)" if a.no_retrieval else "RAG") + (", no judge" if a.no_judge else ""))
    cfg_line = (f"{len(qs)} questions · {mode} · k={a.k} · embedding `{CFG['embedding']['model']}` · "
                f"model `{CFG['llm']['model']}` @ `{CFG['llm']['base_url']}`" +
                ("" if a.retrieval_only or a.no_judge else f" · judge `{CFG['judge']['model']}`"))
    print(cfg_line)

    # --workers > 1 sends several questions at once. Ollama mostly handles one request at a time,
    # but vLLM batches parallel requests, so --workers 8 makes a full run several times faster.
    # Open ChromaDB and load the embedding model once, before the worker threads start. If 8 threads
    # do it at the same moment, Chroma's client setup races and fails with "Could not connect to
    # tenant default_tenant".
    collection(CFG["build"]["collection"])
    recs = []
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        for i, rec in enumerate(ex.map(lambda q: run_one(q, a), qs), 1):
            recs.append(rec)
            print(f"  {i}/{len(qs)} {rec['id']}", end="\r", flush=True)
    print()

    with (out / "eval.jsonl").open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = summarise(recs, a.k)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    # Everything needed to say exactly what was run (the course asks for configs, model versions, prompts).
    judged = not (a.retrieval_only or a.no_judge)
    run = {"timestamp": datetime.now().isoformat(timespec="seconds"), "mode": mode, "k": a.k,
           "questions": len(qs), "args": vars(a), "embedding": CFG["embedding"]["model"],
           "retrieval": CFG["retrieval"], "model": CFG["llm"]["model"], "base_url": CFG["llm"]["base_url"],
           "llm_settings": {x: CFG["llm"].get(x) for x in ("temperature", "max_tokens", "disable_thinking")},
           "system_prompt": CLOSED_BOOK_PROMPT if a.no_retrieval else CFG["llm"]["system_prompt"],
           "judge": {"model": CFG["judge"]["model"], "base_url": CFG["judge"]["base_url"],
                     **{x: CFG["judge"].get(x) for x in ("temperature", "max_tokens", "disable_thinking")}}
           if judged else None,
           "bootstrap_resamples": BOOT}
    (out / "run.json").write_text(json.dumps(run, indent=1, ensure_ascii=False), encoding="utf-8")
    write_report(out / "report.md", summary, recs, a, cfg_line)
    if a.human_sample and not a.retrieval_only:
        write_human_sheet(out / "human_labels.csv", recs, a.human_sample)

    allm = summary["ALL"]
    print("  ".join(f"{m}={v}" for m, v in allm.items()
                    if v is not None and not m.endswith(("_ci", "_n"))))
    print(f"wrote {out}/report.md")


if __name__ == "__main__":
    main()
