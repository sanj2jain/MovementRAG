#!/bin/bash
# FULL EVALUATION on NYU HPC Cloud Bursting: Qwen3-8B answers (GPU 0), Qwen3-32B-AWQ judges (GPU 1). 2 × A100 40 GB.
#
#   sbatch hpc/eval.sbatch                                  # full scorecard + 20 rows for hand-labelling
#   sbatch hpc/eval.sbatch --limit 10                       # quick smoke test on 10 questions
#   sbatch hpc/eval.sbatch --no-judge                       # retrieval + citations only
#   sbatch --partition=c12m85-a100-1 --gres=gpu:1 --cpus-per-task=8 --mem=64G \
#          --export=ALL,JUDGE=self hpc/eval.sbatch          # one GPU: Qwen3-8B judges itself (weaker, half the GPU hours)
#
# Any arguments after the script name go straight to _rag/evaluate.py, for both runs below.
# Each job makes two runs on the same questions: baseline A (closed book, no sources) and the RAG system,
# then compares them (BASELINE=0 skips the baseline; it adds roughly a third to the run time).
# Results: _rag/eval/<timestamp>-job<id>-closed-book/ and …-rag/ (report.md, summary.json with 95% CIs,
# run.json, and compare.md in the -rag folder) → the "Results" cell of hpc/MovementRAG.ipynb zips them
# Budget: 300 GPU hours for the semester. This job bills 2 GPUs for as long as it runs (2 h max = 4 GPU hours).
#SBATCH --job-name=eval
#SBATCH --account=csci_ga_3033_91-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=hpc/logs/%x-%j.out

source hpc/common.sh
check_setup
check_env

ARGS=("$@")
[[ ${#ARGS[@]} -eq 0 ]] && ARGS=(--human-sample 20)

echo "Job $SLURM_JOB_ID on $(hostname)"; nvidia-smi --query-gpu=index,name,memory.total --format=csv

start_vllm 0 "$GEN_MODEL" 8000
if [[ "${JUDGE:-}" == "self" ]]; then
  JUDGE_PORT=8000; JUDGE_MODEL_NAME="$GEN_MODEL"
else
  JUDGE_PORT=8001; start_vllm 1 "$JUDGE_MODEL_NAME" 8001
fi
wait_for_vllm 8000
wait_for_vllm "$JUDGE_PORT"

export LLM_BASE_URL=http://localhost:8000/v1        LLM_MODEL="$GEN_MODEL"
export JUDGE_BASE_URL="http://localhost:$JUDGE_PORT/v1" JUDGE_MODEL="$JUDGE_MODEL_NAME"

# Baseline A (closed book: same model, no sources) runs first in the same job, while the models are
# already loaded, so it costs minutes rather than a second node boot. The RAG run goes last, so it is
# the newest folder (what the notebook's report cell shows), and the paired comparison is written into
# it as compare.md. Skip the baseline with --export=ALL,BASELINE=0, and it is skipped automatically for
# modes where it makes no sense (retrieval only, or a run you already made closed book).
STAMP="_rag/eval/$(date +%Y%m%d-%H%M%S)-job${SLURM_JOB_ID:-local}"
if [[ "${BASELINE:-1}" != 0 && ! " ${ARGS[*]} " =~ \ --(retrieval-only|no-retrieval|out|compare|agreement)[\ =] ]]; then
  in_env python _rag/evaluate.py --workers 8 --no-retrieval --out "$STAMP-closed-book" "${ARGS[@]}"
  in_env python _rag/evaluate.py --workers 8 --out "$STAMP-rag" "${ARGS[@]}"
  in_env python _rag/evaluate.py --compare "$STAMP-closed-book" "$STAMP-rag"
else
  in_env python _rag/evaluate.py --workers 8 "${ARGS[@]}"
fi

echo "Done. Newest result folder: $(ls -td _rag/eval/*/ | head -1)"
