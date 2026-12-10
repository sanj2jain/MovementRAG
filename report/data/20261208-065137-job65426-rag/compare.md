# Paired comparison, 2026-12-08 02:06

- **A:** `20261208-065137-job65426-closed-book` (closed book (no retrieval), model `Qwen/Qwen3-8B`)
- **B:** `20261208-065137-job65426-rag` (RAG, model `Qwen/Qwen3-8B`)
- 100 questions in both runs. Δ = B − A per question; CI = 95% paired bootstrap; p = two-sided exact sign test on better vs worse (ties dropped).

| metric | n | A | B | Δ (B−A) | 95% CI of Δ | B better | B worse | tied | sign-test p |
|---|---|---|---|---|---|---|---|---|---|
| mrr | 90 | 0.872 | 0.872 | 0.0 | [0.0, 0.0] | 0 | 0 | 90 |  |
| ndcg@6 | 90 | 0.872 | 0.872 | 0.0 | [0.0, 0.0] | 0 | 0 | 90 |  |
| keypoint_recall | 96 | 0.247 | 0.791 | 0.544 | [0.471, 0.615] | 80 | 4 | 12 | 0.0 |
| faithfulness | 78 | 0.448 | 0.946 | 0.498 | [0.414, 0.589] | 60 | 2 | 16 | 0.0 |
| behavior_correct | 86 | 0.279 | 0.593 | 0.314 | [0.186, 0.453] | 34 | 7 | 45 | 0.0 |
| declined | 96 | 0.042 | 0.0 | -0.042 | [-0.083, -0.01] | 0 | 4 | 92 | 0.125 |
| latency_s | 100 | 3.387 | 2.415 | -0.972 | [-1.187, -0.74] | 16 | 84 | 0 | 0.0 |

Lower is better for `declined` on answerable questions and for `latency_s`; higher is better for the rest. `n` differs per metric because each applies to different question types (e.g. behavior_correct is not scored for closed-book unanswerable questions).
