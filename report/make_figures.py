#!/usr/bin/env python3
"""Make the final report's figures and numbers from the evaluation data in report/data/.

  python3 report/make_figures.py            # writes report/figures/*.pdf and report/data/derived.json

Inputs (copied from the git-ignored _rag/eval/ so the report can be rebuilt from the repo alone):
  data/20261208-065137-job65426-{rag,closed-book}/eval.jsonl   main run (NYU HPC job 65426)
  data/20261208-062917-job65375-{rag,closed-book}/eval.jsonl   repeat run (job 65375)
  data/retrieval_ablation.json                                 _rag/ablate_retrieval.py --out report/data
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA, FIG = HERE / "data", HERE / "figures"
MAIN = "20261208-065137-job65426"
REPEAT = "20261208-062917-job65375"

# Categorical slots in fixed order (dataviz reference palette, light mode); text stays in text inks.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "pdf.fonttype": 42,
})

# A refusal, read literally: the answer says the sources/notes do not cover the question.
REFUSAL = re.compile(r"(sources?|notes?|information)[^.]{0,60}\b(do not|don't|does not|doesn't|cannot|can't|not)\b"
                     r"[^.]{0,40}\b(mention|cover|include|contain|provide|answer|explicitly)"
                     r"|cannot be answered|can't be answered|i (do not|don't) (have information|know)", re.I)


def load(run: str) -> list[dict]:
    return [json.loads(l) for l in (DATA / run / "eval.jsonl").read_text().splitlines() if l.strip()]


def boot(xs: list[float], reps: int = 2000, seed: int = 0) -> tuple[float, float]:
    rnd, n = random.Random(seed), len(xs)
    m = sorted(sum(rnd.choices(xs, k=n)) / n for _ in range(reps))
    return m[int(0.025 * reps)], m[int(0.975 * reps) - 1]


def paired(a: list[dict], b: list[dict], metric: str) -> dict:
    """Means of A and B on the questions where both have the metric, and the paired bootstrap CI of B − A."""
    ib = {r["id"]: r for r in b}
    pairs = [(r[metric], ib[r["id"]][metric]) for r in a
             if r.get(metric) is not None and ib.get(r["id"], {}).get(metric) is not None]
    xa, xb = [float(x) for x, _ in pairs], [float(y) for _, y in pairs]
    d = [y - x for x, y in zip(xa, xb)]
    return {"n": len(pairs), "a": sum(xa) / len(xa), "b": sum(xb) / len(xb),
            "a_ci": boot(xa), "b_ci": boot(xb), "delta": sum(d) / len(d), "delta_ci": boot(d),
            "better": sum(v > 0 for v in d), "worse": sum(v < 0 for v in d)}


def fig_closed_vs_rag(cb, rag, out):
    metrics = [("keypoint_recall", "Key-point recall"), ("faithfulness", "Faithfulness"),
               ("behavior_correct", "Correct behaviour")]
    res = {m: paired(cb, rag, m) for m, _ in metrics}
    fig, ax = plt.subplots(figsize=(3.35, 1.9))
    for i, (m, label) in enumerate(metrics):
        r = res[m]
        for off, key, col, mk, name in ((-0.12, "a", ORANGE, "s", "Closed book"), (0.12, "b", BLUE, "o", "RAG")):
            lo, hi = r[key + "_ci"]
            ax.errorbar(i + off, r[key], yerr=[[r[key] - lo], [hi - r[key]]], fmt=mk, color=col, ms=5,
                        elinewidth=1.4, capsize=0, label=name if i == 0 else None,
                        markeredgecolor="white", markeredgewidth=0.8)
            ax.annotate(f"{r[key]:.2f}", (i + off, r[key]), xytext=(-12 if off < 0 else 5, 0),
                        textcoords="offset points", va="center", ha="right" if off < 0 else "left",
                        fontsize=6.5, color=INK)
        ax.text(i, -0.2, f"n = {r['n']}", ha="center", fontsize=6.5, color=INK2)
    ax.set_xticks(range(3), [l for _, l in metrics])
    ax.set_ylim(-0.28, 1.22)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlim(-0.62, 2.55)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Mean score (0–1)")
    ax.legend(loc="upper center", frameon=False, ncol=2, handletextpad=0.3, columnspacing=1,
              bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    plt.close(fig)
    return res


def fig_ablation(abl, out):
    t = abl["table"]
    variants = [("dense-bge", "Dense bge-small (deployed)", BLUE, "o"),
                ("hybrid-rrf", "Hybrid RRF (bge + BM25)", YELLOW, "D"),
                ("dense-minilm", "Dense MiniLM-L6", ORANGE, "s"),
                ("bm25", "BM25", AQUA, "^")]
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.85), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    for v, label, col, mk in variants:
        rows = sorted((r for r in t if r["variant"] == v), key=lambda r: r["k"])
        ax.plot([r["k"] for r in rows], [r["recall"] for r in rows], marker=mk, color=col, lw=1.5, ms=4,
                label=label, markeredgecolor="white", markeredgewidth=0.6)
    ax.set_xticks([3, 6, 10])
    ax.set_xlabel("k (chunks given to the model)")
    ax.set_ylabel("recall@k")
    ax.set_ylim(0.75, 1.0)
    ax = axes[1]
    mrr = [(next(r for r in t if r["variant"] == v and r["k"] == 6), label, col) for v, label, col, _ in variants]
    for i, (r, label, col) in enumerate(mrr):
        lo, hi = r["mrr_ci"]
        ax.barh(i, r["mrr"], color=col, height=0.6)
        ax.plot([lo, hi], [i, i], color=INK, lw=0.9)
        ax.text(0.02, i, f"{r['mrr']:.2f}", va="center", fontsize=6.5, color="white" if col == BLUE else INK)
    ax.set_yticks(range(4), ["bge", "hybrid", "MiniLM", "BM25"])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("MRR (top 20)")
    ax.grid(axis="y", visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.02), handlelength=1.6, columnspacing=0.8)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.83))
    fig.savefig(out)
    plt.close(fig)


def fig_distance(abl, out, threshold: float):
    s = abl["distance_separation"]["dense-bge"]
    fig, ax = plt.subplots(figsize=(3.35, 1.4))
    rnd = random.Random(1)
    for y, key, col, mk, label in ((1, "answerable", BLUE, "o", "Answerable (n = 90)"),
                                   (0, "unanswerable", ORANGE, "s", "Unanswerable (n = 10)")):
        xs = s[key]
        ax.scatter(xs, [y + rnd.uniform(-0.17, 0.17) for _ in xs], s=12, color=col, marker=mk,
                   edgecolor="white", linewidth=0.5, zorder=3)
    ax.axvline(threshold, color=INK, lw=0.9, ls="--")
    ax.text(threshold - 0.004, 1.42, f"threshold {threshold:.2f}", fontsize=6.5, color=INK, ha="right")
    ax.axvline(0.55, color=INK2, lw=0.9, ls=":")
    ax.text(0.545, 1.42, "max_distance 0.55", fontsize=6.5, color=INK2, ha="right")
    ax.set_yticks([0, 1], ["Unanswerable\n(n = 10)", "Answerable\n(n = 90)"])
    ax.set_ylim(-0.5, 1.6)
    ax.set_xlim(0.05, 0.58)
    ax.set_xlabel("Cosine distance of the closest chunk")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    plt.close(fig)


def by_type(rag) -> dict:
    out = {}
    for t in ("factual", "explanatory", "comparison", "synthesis", "person", "how_to", "unanswerable"):
        rs = [r for r in rag if r["question_type"] == t]
        row = {"n": len(rs)}
        for m in ("recall@6", "keypoint_recall", "faithfulness", "behavior_correct"):
            xs = [float(r[m]) for r in rs if r.get(m) is not None]
            row[m] = round(sum(xs) / len(xs), 2) if xs else None
            row[m + "_n"] = len(xs)
        out[t] = row
    return out


def main():
    FIG.mkdir(exist_ok=True)
    rag, cb = load(MAIN + "-rag"), load(MAIN + "-closed-book")
    rag2, cb2 = load(REPEAT + "-rag"), load(REPEAT + "-closed-book")
    abl = json.loads((DATA / "retrieval_ablation.json").read_text())

    main_cmp = fig_closed_vs_rag(cb, rag, FIG / "closed_vs_rag.pdf")
    fig_ablation(abl, FIG / "retrieval_ablation.pdf")

    # Distance threshold: the largest value that keeps >= 89 of 90 answerable questions (chosen on the test set).
    ans = sorted(abl["distance_separation"]["dense-bge"]["answerable"])
    una = abl["distance_separation"]["dense-bge"]["unanswerable"]
    thr = round(ans[-2] + 0.005, 2)
    fig_distance(abl, FIG / "distance.pdf", thr)

    # Judge audit
    def refusals(rs):
        return {r["id"]: bool(REFUSAL.search(r["model_answer"] or "")) for r in rs}
    una_ids = [r["id"] for r in rag if r["question_type"] == "unanswerable"]
    rag_ref, cb_ref = refusals(rag), refusals(cb)
    answerable_beh = [r for r in rag if r["question_type"] != "unanswerable" and r.get("behavior_correct") is not None]
    kp_when = lambda ok: [r["keypoint_recall"] for r in answerable_beh
                          if r["behavior_correct"] == ok and r.get("keypoint_recall") is not None]
    words = lambda rs: sum(len((r["model_answer"] or "").split()) for r in rs) / len(rs)
    derived = {
        "paired_main": main_cmp,
        "paired_repeat": {m: paired(cb2, rag2, m) for m in ("keypoint_recall", "faithfulness", "behavior_correct")},
        "latency": paired(cb, rag, "latency_s"),
        "by_type_rag": by_type(rag),
        "judge_failures": {"rag": sum(not r.get("judge_ok") for r in rag), "closed_book": sum(not r.get("judge_ok") for r in cb)},
        "judge_declined_rag": sum(bool(r.get("declined")) for r in rag),
        "rule_refusals_unanswerable": {"rag": sum(rag_ref[i] for i in una_ids), "closed_book": sum(cb_ref[i] for i in una_ids)},
        "rule_refusals_answerable_rag": sum(v for k, v in rag_ref.items() if k not in una_ids),
        "kp_when_behavior_false": [round(sum(x) / len(x), 2), len(x)] if (x := kp_when(False)) else None,
        "kp_when_behavior_true": [round(sum(x) / len(x), 2), len(x)] if (x := kp_when(True)) else None,
        "mean_words": {"rag": round(words(rag), 1), "closed_book": round(words(cb), 1)},
        "distance_threshold": {"value": thr, "unanswerable_flagged": sum(d > thr for d in una),
                               "answerable_flagged": sum(d > thr for d in ans)},
    }
    (DATA / "derived.json").write_text(json.dumps(derived, indent=1, default=float))
    print(json.dumps({k: v for k, v in derived.items() if k not in ("paired_main", "paired_repeat")}, indent=1))
    for name, d in (("main", derived["paired_main"]), ("repeat", derived["paired_repeat"])):
        for m, r in d.items():
            print(name, m, r["n"], round(r["a"], 3), round(r["b"], 3), round(r["delta"], 3),
                  [round(x, 3) for x in r["delta_ci"]], r["better"], r["worse"])


if __name__ == "__main__":
    main()
