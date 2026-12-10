# Paired comparison, 2026-12-08 01:43

- **A:** `20261208-062917-job65375-closed-book` (closed book (no retrieval), model `Qwen/Qwen3-8B`)
- **B:** `20261208-062917-job65375-rag` (RAG, model `Qwen/Qwen3-8B`)
- 100 questions in both runs. Δ = B − A per question; CI = 95% paired bootstrap; p = two-sided exact sign test on better vs worse (ties dropped).

| metric | n | A | B | Δ (B−A) | 95% CI of Δ | B better | B worse | tied | sign-test p |
|---|---|---|---|---|---|---|---|---|---|
| mrr | 90 | 0.872 | 0.872 | 0.0 | [0.0, 0.0] | 0 | 0 | 90 |  |
| ndcg@6 | 90 | 0.872 | 0.872 | 0.0 | [0.0, 0.0] | 0 | 0 | 90 |  |
| keypoint_recall | 95 | 0.234 | 0.799 | 0.565 | [0.493, 0.633] | 80 | 4 | 11 | 0.0 |
| faithfulness | 77 | 0.49 | 0.95 | 0.461 | [0.369, 0.551] | 58 | 1 | 18 | 0.0 |
| behavior_correct | 85 | 0.153 | 0.612 | 0.459 | [0.341, 0.576] | 42 | 3 | 40 | 0.0 |
| declined | 95 | 0.063 | 0.0 | -0.063 | [-0.126, -0.021] | 0 | 6 | 89 | 0.0312 |
| latency_s | 100 | 3.469 | 2.396 | -1.074 | [-1.314, -0.843] | 14 | 85 | 1 | 0.0 |

Lower is better for `declined` on answerable questions and for `latency_s`; higher is better for the rest. `n` differs per metric because each applies to different question types (e.g. behavior_correct is not scored for closed-book unanswerable questions).
