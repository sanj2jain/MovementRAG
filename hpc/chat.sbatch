#!/bin/bash
# CHAT APP on NYU HPC Cloud Bursting: Qwen3-8B on vLLM + the Gradio website, on one A100 40 GB.
#
#   sbatch hpc/chat.sbatch            then read hpc/logs/chat-<jobid>.out for the address to open (the notebook shows it)
#   sbatch hpc/chat.sbatch --share    if the Open OnDemand address doesn't load: a temporary public
#                                     gradio.live link instead (still behind APP_USERNAME / APP_PASSWORD)
#   scancel <jobid>                   when you're done (stops the GPU-hour meter)
#
# This is for you and your course team to try the assistant, not a public website: jobs end at --time,
# and cloud nodes whose GPU sits nearly idle for 20 minutes are shut down, so keep sessions short and busy.
# Arguments after the script name go to _rag/app.py.
# Needs LLM_API_KEY, APP_USERNAME and APP_PASSWORD in ~/MovementRAG/.env, because other cluster users can reach the node.
#SBATCH --job-name=chat
#SBATCH --account=csci_ga_3033_91-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=hpc/logs/%x-%j.out

source hpc/common.sh
check_setup
check_env

[[ -n "${APP_USERNAME:-}" && -n "${APP_PASSWORD:-}" && -n "${LLM_API_KEY:-}" ]] || {
  echo "Set LLM_API_KEY, APP_USERNAME and APP_PASSWORD in ~/MovementRAG/.env first (see docs/HPC.md)." >&2; exit 1; }

PORT="${APP_PORT:-7860}"
NODE=$(hostname -s)
OOD_URL="${OOD_URL:-https://ood.burst.hpc.nyu.edu}"

start_vllm 0 "$GEN_MODEL" 8000
wait_for_vllm 8000
export LLM_BASE_URL=http://localhost:8000/v1 LLM_MODEL="$GEN_MODEL"

if [[ " $* " == *" --share "* ]]; then
  WHERE="the https://….gradio.live link Gradio prints below"
else
  # Open OnDemand forwards /rnode/<node>/<port>/ to that port on the compute node (you must be logged in
  # to OOD). Gradio needs to know that prefix to build its links.
  export GRADIO_ROOT_PATH="/rnode/$NODE/$PORT"
  WHERE="$OOD_URL/rnode/$NODE/$PORT/   (NYU VPN off campus; log in to OOD first)"
fi

cat <<EOF

================================================================================
 MovementRAG is starting on $NODE (job $SLURM_JOB_ID). In your browser, open:

   $WHERE

 and log in with APP_USERNAME / APP_PASSWORD.
 Page doesn't load?  scancel $SLURM_JOB_ID  and resubmit with:  sbatch hpc/chat.sbatch --share
 Stop with:  scancel $SLURM_JOB_ID
================================================================================

EOF

in_env python _rag/app.py --host 0.0.0.0 --port "$PORT" "$@"
